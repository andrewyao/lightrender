//! Draws a game's `Ocean`: a fan of rings ahead of the eye, close together
//! near it and reaching the horizon, that `ocean.wgsl` moves and lights;
//! and the sky over it, which it mirrors.

use bytemuck::{Pod, Zeroable};

use super::{DEPTH_FORMAT, Layer, Mesh, scene_target, scene_wgsl};
use crate::camera::View;
use crate::ocean::{Detail, MAX_RINGS, MAX_WAVES, Ocean};

/// The scene shader, then the sea's own.
pub(crate) fn ocean_wgsl() -> String {
    [scene_wgsl(None).as_str(), include_str!("../ocean.wgsl")].concat()
}

/// `Sea` in the shader.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct Sea {
    waves: [[f32; 4]; MAX_WAVES],
    phases: [[f32; 4]; MAX_WAVES],
    rings: [[f32; 4]; MAX_RINGS],
    deep: [f32; 4],
    glow: [f32; 4],
    look: [f32; 4],
    hull: [f32; 4],
    hull_size: [f32; 4],
    fish: [f32; 4],
    fish_way: [f32; 4],
}

/// The nearest ring, and the farthest, in metres from the eye.
const NEAREST: f32 = 0.15;
const FARTHEST: f32 = 6000.0;
/// Half the angle the fan covers, in radians, at its narrowest: wider than
/// any lens sees while it looks near level.
const FAN: f32 = 1.35;

impl Sea {
    fn new(o: &Ocean, view: &View) -> Sea {
        let mut waves = [[0.0; 4]; MAX_WAVES];
        let mut phases = [[0.0, 1.0, 1.0, 0.0]; MAX_WAVES];
        for (i, w) in o.waves.iter().take(MAX_WAVES).enumerate() {
            let k = w.k();
            waves[i] = [k.x, k.y, w.amplitude, w.gather];
            phases[i] = [w.turned(o.seconds), o.reach(w), w.length.max(0.1), 0.0];
        }
        let mut rings = [[0.0; 4]; MAX_RINGS];
        for (i, r) in o.rings.iter().take(MAX_RINGS).enumerate() {
            rings[i] = [r.center.x, r.center.y, r.age, r.strength];
        }
        // The way the lens points: the middle of the picture, unprojected.
        let inverse = view.view_proj().inverse();
        let ahead = inverse.project_point3(glam::Vec3::new(0.0, 0.0, 0.5)) - view.eye;
        let down = ahead.normalize_or(glam::Vec3::Z).y.abs();
        // Looking steeply down, what is behind the feet shows too.
        let half = FAN.max((down - 0.45) * 8.0).min(std::f32::consts::PI);
        let [dr, dg, db] = o.deep;
        let [gr, gg, gb] = o.glow;
        let (hull, half_size) = o.hull.map_or(([0.0; 4], [0.0; 2]), |h| {
            let (sin, cos) = h.yaw.sin_cos();
            ([h.center.x, h.center.y, sin, cos], [h.half.y, h.half.x])
        });
        let (fish, way) = o.shade.map_or(([0.0; 4], [0.0; 4]), |s| {
            let (sin, cos) = s.yaw.sin_cos();
            (s.at.extend(s.length).into(), [sin, cos, 0.0, 0.0])
        });
        Sea {
            waves,
            phases,
            rings,
            deep: [dr, dg, db, o.waves.len().min(MAX_WAVES) as f32],
            glow: [gr, gg, gb, f32::from(o.detail.ripples)],
            look: [
                o.ripple,
                o.foam,
                o.cloud,
                o.rings.len().min(MAX_RINGS) as f32,
            ],
            hull,
            hull_size: [half_size[0], half_size[1], ahead.x.atan2(ahead.z), half],
            fish,
            fish_way: way,
        }
    }
}

/// The sea's pipelines and buffers, made when a game first has one.
#[derive(Debug)]
pub(super) struct Water {
    surface: wgpu::RenderPipeline,
    sky: wgpu::RenderPipeline,
    uniform: wgpu::Buffer,
    group: wgpu::BindGroup,
    mesh: Mesh,
    detail: Detail,
}

/// The fan at `detail`: each vertex is (share across, -1 to 1; metres out).
fn fan(device: &wgpu::Device, detail: Detail) -> Mesh {
    let (across, out) = (
        u32::from(detail.across.max(2)),
        u32::from(detail.out.max(2)),
    );
    let mut vertices = Vec::with_capacity((across * out) as usize);
    for j in 0..out {
        let r = NEAREST * (FARTHEST / NEAREST).powf(j as f32 / (out - 1) as f32);
        for i in 0..across {
            vertices.push([i as f32 / (across - 1) as f32 * 2.0 - 1.0, r]);
        }
    }
    let mut indices = Vec::with_capacity(((across - 1) * (out - 1) * 6) as usize);
    // Nearest first, so a near crest hides what is behind it for free.
    for j in 0..out - 1 {
        for i in 0..across - 1 {
            let a = j * across + i;
            let c = a + across;
            indices.extend([a, a + 1, c, a + 1, c + 1, c]);
        }
    }
    Mesh::new32(device, &vertices, &indices)
}

impl Water {
    pub(super) fn new(
        device: &wgpu::Device,
        globals: &wgpu::BindGroupLayout,
        shadow: &wgpu::BindGroupLayout,
        hdr: bool,
        output: wgpu::TextureFormat,
        detail: Detail,
    ) -> Water {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ocean"),
            source: wgpu::ShaderSource::Wgsl(ocean_wgsl().into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ocean"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 5,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<Sea>() as u64),
                },
                count: None,
            }],
        });
        let uniform = super::uniform_buffer(device, std::mem::size_of::<Sea>() as u64);
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ocean"),
            layout: &layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 5,
                resource: uniform.as_entire_binding(),
            }],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ocean"),
            bind_group_layouts: &[Some(globals), Some(shadow), Some(&layout)],
            immediate_size: 0,
        });
        let attrs = wgpu::vertex_attr_array![0 => Float32x2];
        let vertices = [Some(wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<[f32; 2]>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &attrs,
        })];
        let make = |label, vs, fs, buffers: &[Option<wgpu::VertexBufferLayout<'_>>], solid| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some(vs),
                    compilation_options: Default::default(),
                    buffers,
                },
                primitive: Default::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(solid),
                    depth_compare: Some(if solid {
                        wgpu::CompareFunction::Greater
                    } else {
                        wgpu::CompareFunction::Always
                    }),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(fs),
                    compilation_options: Default::default(),
                    targets: &[Some(scene_target(hdr, output, Layer::Lit))],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        Water {
            surface: make("ocean", "vs_ocean", "fs_ocean", &vertices, true),
            sky: make("ocean sky", "vs_sky", "fs_ocean_sky", &[], false),
            uniform,
            group,
            mesh: fan(device, detail),
            detail,
        }
    }

    /// Takes the sea as it is this frame.
    pub(super) fn set(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        o: &Ocean,
        view: &View,
    ) {
        if self.detail != o.detail {
            self.mesh = fan(device, o.detail);
            self.detail = o.detail;
        }
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&Sea::new(o, view)));
    }

    /// The sky, behind everything: draw it first.
    pub(super) fn draw_sky(&self, pass: &mut wgpu::RenderPass<'_>) {
        pass.set_pipeline(&self.sky);
        pass.set_bind_group(2, &self.group, &[]);
        pass.draw(0..3, 0..1);
    }

    /// The water: draw it after what may hide it.
    pub(super) fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        pass.set_pipeline(&self.surface);
        pass.set_bind_group(2, &self.group, &[]);
        pass.set_vertex_buffer(0, self.mesh.vertices.slice(..));
        pass.set_index_buffer(self.mesh.indices.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(0..self.mesh.count, 0, 0..1);
    }

    pub(super) fn triangles(&self) -> u64 {
        u64::from(self.mesh.count / 3)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_shader_holds_as_many_waves_and_rings_as_the_engine_sends() {
        let source = ocean_wgsl();
        assert!(source.contains(&format!("waves: array<vec4<f32>, {MAX_WAVES}>")));
        assert!(source.contains(&format!("phases: array<vec4<f32>, {MAX_WAVES}>")));
        assert!(source.contains(&format!("rings: array<vec4<f32>, {MAX_RINGS}>")));
    }
}
