use crate::codegen::devices::tpu::Tpu;

impl super::layouts::TiledAttentions for Tpu {
    fn check(name: &str, body: &crate::graph::Graph) -> Result<(), String> {
        crate::codegen::attention::tpu::kernel(name, body).map(|_| ())
    }

    fn run(graph: &mut crate::graph::Graph) -> Result<(), String> {
        super::layouts::apply::<Self>(graph)
    }
}
