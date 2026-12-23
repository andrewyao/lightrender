//! The renderer. It knows nothing about any game: callers describe a frame
//! as lit shapes, models, figures, and ground wedges (`draw`) seen through
//! a `View`. It builds for wasm32 (WebGPU, else WebGL2) and natively for
//! headless PNGs.
//!
//! - `draw`    the draw model, plus the avatar figure.
//! - `assets`  the people, animals, and models a game installs.
//! - `camera`  follow and orbit cameras.
//! - `figure`  skinned people and animals, posed on the CPU.
//! - `mesh`    unit meshes for each shape.
//! - `model`   static textured models a game places: trees, rocks, tools.
//! - `ocean`   the open sea a game may have in place of the ground.
//! - `render`  the GPU passes. Draws into any texture view.
//!   - `cull`    what each pass draws: frustum, fog, far twins, batching.
//!   - `shadow`  the sun's cascaded shadow maps.
//! - `post`    bloom, tone mapping, and the overlay, after the scene.
//! - `scene`   helpers for building a frame: rods, aimed parts, the eased eye.
//! - `web`     (wasm) fetching a game's asset files, apart from the wasm.
//! - `*.wgsl`  the scene shader and the post pass, each after `tone.wgsl`.
//!   - `custom.wgsl` the contract for a game's own surfaces.
//!
//! A game may colour some instances itself: it installs WGSL defining
//! `custom_surface` (`assets::Assets::surfaces`), written against
//! `custom.wgsl`, and gives those instances a surface slot
//! (`Instance::with_surface`). Its function says each point's colour,
//! glow, and sheen; the instance's material still lays its grain and light
//! over them, and the renderer shadows, fogs, and tone maps them.

use std::fmt;

pub mod assets;
pub mod camera;
pub mod draw;
pub mod figure;
mod mesh;
pub mod model;
pub mod ocean;
mod post;
mod render;
pub mod scene;
#[cfg(target_arch = "wasm32")]
pub mod web;

#[cfg(not(target_arch = "wasm32"))]
mod headless;
#[cfg(not(target_arch = "wasm32"))]
pub use headless::{Offscreen, TARGET_FORMAT, write_png};

pub use camera::{FollowCamera, OrbitCamera, View};
pub use draw::{
    AVATAR_HEIGHT, Environment, FogCut, Grade, Instance, MAX_LIGHTS, Material, PointLight,
    SceneDraw, Shape, Terrain, Veil, Wedge, facing,
};
pub use model::{ModelId, ModelInfo, Placed};
pub use post::hdr_supported;
pub use render::{Output, Renderer};

#[cfg(test)]
#[path = "../tests/fixture/mod.rs"]
mod fixture;

/// A configured device and surface, ready to draw a frame.
#[derive(Debug)]
pub struct Gpu {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    renderer: Renderer,
}

#[derive(Debug)]
pub enum InitError {
    Surface(wgpu::CreateSurfaceError),
    Adapter(wgpu::RequestAdapterError),
    Device(wgpu::RequestDeviceError),
    UnsupportedSurface,
}

impl fmt::Display for InitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            InitError::Surface(e) => write!(f, "surface: {e}"),
            InitError::Adapter(e) => write!(f, "adapter: {e}"),
            InitError::Device(e) => write!(f, "device: {e}"),
            InitError::UnsupportedSurface => f.write_str("surface not supported by adapter"),
        }
    }
}

impl std::error::Error for InitError {}

/// WebGL2 cannot meet wgpu's default limits.
fn limits(adapter: &wgpu::Adapter) -> wgpu::Limits {
    wgpu::Limits::downlevel_webgl2_defaults().using_resolution(adapter.limits())
}

impl Gpu {
    /// Picks WebGPU when the browser exposes it and WebGL2 otherwise.
    pub async fn new(
        target: impl Into<wgpu::SurfaceTarget<'static>>,
        width: u32,
        height: u32,
        installed: assets::Installed,
    ) -> Result<Gpu, InitError> {
        let instance = wgpu::util::new_instance_with_webgpu_detection(
            wgpu::InstanceDescriptor::new_without_display_handle(),
        )
        .await;
        let surface = instance
            .create_surface(target)
            .map_err(InitError::Surface)?;
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                compatible_surface: Some(&surface),
                ..Default::default()
            })
            .await
            .map_err(InitError::Adapter)?;
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("lightrender"),
                required_limits: limits(&adapter),
                ..Default::default()
            })
            .await
            .map_err(InitError::Device)?;
        let config = surface
            .get_default_config(&adapter, width.max(1), height.max(1))
            .ok_or(InitError::UnsupportedSurface)?;
        surface.configure(&device, &config);
        let renderer = Renderer::new(
            &device,
            &queue,
            config.format,
            hdr_supported(&adapter),
            installed,
        );
        Ok(Gpu {
            surface,
            device,
            queue,
            config,
            renderer,
        })
    }

    #[cfg(target_arch = "wasm32")]
    pub async fn from_canvas(
        canvas: web_sys::HtmlCanvasElement,
        installed: assets::Installed,
    ) -> Result<Gpu, InitError> {
        let (w, h) = (canvas.width(), canvas.height());
        Gpu::new(wgpu::SurfaceTarget::Canvas(canvas), w, h, installed).await
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        self.config.width = width.max(1);
        self.config.height = height.max(1);
        self.surface.configure(&self.device, &self.config);
    }

    pub fn size(&self) -> [u32; 2] {
        [self.config.width, self.config.height]
    }

    /// See `Renderer::set_bloom`.
    pub fn set_bloom(&mut self, on: bool) {
        self.renderer.set_bloom(on);
    }

    /// See `Renderer::set_ocean`.
    pub fn set_ocean(&mut self, ocean: Option<ocean::Ocean>) {
        self.renderer.set_ocean(ocean);
    }

    /// See `Renderer::set_terrain`.
    pub fn set_terrain(&mut self, id: u64, terrain: &Terrain) {
        self.renderer.set_terrain(&self.device, id, terrain);
    }

    /// See `Renderer::drop_terrain`.
    pub fn drop_terrain(&mut self, id: u64) {
        self.renderer.drop_terrain(id);
    }

    /// See `Renderer::load_pack`.
    pub fn load_pack(&mut self, bytes: &[u8]) -> Result<Vec<figure::Character>, figure::BadAsset> {
        self.renderer.load_pack(&self.device, &self.queue, bytes)
    }

    /// See `Renderer::drop_pack`.
    pub fn drop_pack(&mut self, characters: &[figure::Character]) {
        self.renderer.drop_pack(&self.device, characters);
    }

    /// Triangles the last frame drew, shadows left out.
    pub fn triangles(&self) -> u64 {
        self.renderer.triangles()
    }

    /// Width over height, for a camera's `view`.
    pub fn aspect(&self) -> f32 {
        self.config.width as f32 / self.config.height as f32
    }

    /// The next surface texture. None skips the frame: the surface is not
    /// ready, or it was stale and has been reconfigured.
    fn acquire(&self) -> Option<wgpu::SurfaceTexture> {
        match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(t)
            | wgpu::CurrentSurfaceTexture::Suboptimal(t) => Some(t),
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                self.surface.configure(&self.device, &self.config);
                None
            }
            _ => None,
        }
    }

    /// Draws `scene` as `view` sees it and presents it.
    pub fn draw(&mut self, view: &View, scene: &SceneDraw<'_>) {
        let Some(frame) = self.acquire() else { return };
        let target = frame.texture.create_view(&Default::default());
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("frame"),
            });
        self.renderer.render(
            &self.device,
            &self.queue,
            &mut encoder,
            Output {
                view: &target,
                size: self.size(),
            },
            view,
            scene,
        );
        self.queue.submit([encoder.finish()]);
        self.queue.present(frame);
    }
}
