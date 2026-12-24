//! Murakumo（叢雲） — Seimei上のマテリアル/エフェクト集
//!
//! Seimeiが提供する3Dレンダリング基盤の上に、
//! 再利用可能なプロシージャルマテリアルとエフェクトを提供する。
//!
//! ```rust,ignore
//! let mut mat_pass = murakumo::MaterialPass::new(&renderer);
//! mat_pass.update_camera(&queue, &cam_uniform, time);
//! mat_pass.update_lights(&queue, &lights);
//! mat_pass.upload_params(&queue);
//! mat_pass.render(&device, &queue, &mut render_pass, &draws);
//! ```

pub mod blast;
pub mod bolt;
mod gpu;
pub mod flame;
pub mod liquid;
pub mod materials;
pub mod effect;
pub mod ember;
pub mod glow;
pub mod pass;
pub mod params;
pub mod soap;
pub mod spark;
pub mod twister;
pub mod vapor;
mod volume;

pub use materials::Material;
pub use pass::{
    MaterialPass, MaterialDraw, LayerInstance, MatParamsUniform,
    MATERIAL_COUNT, MATERIAL_NAMES, is_transparent,
};
pub use params::{ParamSpec, PARAMS_PER_MATERIAL, material_params, default_values};
pub use blast::{Blast, BlastPass};
pub use bolt::{BoltPass, BoltSegment};
pub use ember::{EmberPass, Emitter};
pub use glow::GlowPass;
pub use liquid::{Drop, LiquidPass, Ripple};
pub use soap::{SoapBubble, SoapPass};
pub use spark::{Spark, SparkPass};
pub use flame::{Flame, FlamePass};
pub use twister::{Debris, Twister, TwisterPass};
pub use vapor::{Lobe, Vapor, VaporPass, MAX_LOBES};
