use super::{FUSION_SEPARATOR, Lines, Node, Primitive, Scope, TensorType, intern, intern_lines};
use std::fmt;

pub type Var = usize;

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Graph {
    pub(crate) types: Vec<TensorType>,
    pub(crate) inputs: Vec<Var>,
    /// Topological order: each node reads only inputs and earlier nodes' outputs.
    pub(crate) nodes: Vec<Node>,
    pub(crate) outputs: Vec<Var>,
    pub(crate) scope: Scope,
    pub(crate) sources: Lines,
    pub(crate) backward: bool,
}

impl Graph {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn input(&mut self, ty: TensorType) -> Var {
        self.types.push(ty);
        self.inputs.push(self.types.len() - 1);
        self.types.len() - 1
    }

    pub fn set_scope(&mut self, scope: Scope) {
        self.scope = scope;
    }

    pub(crate) fn set_backward(&mut self, backward: bool) {
        self.backward = backward;
    }

    pub fn set_origin(&mut self, node: &Node) {
        self.scope = node.scope;
        self.sources = node.sources;
        self.backward = node.backward;
    }

    pub fn set_origins(&mut self, nodes: &[&Node]) {
        self.scope = nodes.first().map_or(&[], |n| n.scope);
        self.backward = nodes.first().is_some_and(|n| n.backward);
        let mut lines = Vec::new();

        for &line in nodes.iter().flat_map(|n| n.sources) {
            if !lines.contains(&line) {
                lines.push(line);
            }
        }

        self.sources = intern_lines(&lines);
    }

    pub fn apply(&mut self, primitive: Primitive, inputs: &[Var]) -> Result<Var, String> {
        self.check_vars(inputs)?;
        let args: Vec<&TensorType> = inputs.iter().map(|&v| &self.types[v]).collect();
        let ty = primitive.infer(&args)?;
        self.types.push(ty);
        let output = self.types.len() - 1;

        self.nodes.push(Node {
            primitive,
            inputs: inputs.to_vec(),
            output,
            scope: self.scope,
            sources: self.sources,
            label: None,
            backward: self.backward,
        });

        Ok(output)
    }

    pub(crate) fn set_sources(&mut self, v: Var, sources: Lines) {
        if let Some(node) = self.nodes.iter_mut().rev().find(|n| n.output == v) {
            node.sources = sources;
        }
    }

    pub(crate) fn set_label(&mut self, v: Var, label: Option<&'static str>) {
        if let Some(node) = self.nodes.iter_mut().rev().find(|n| n.output == v) {
            node.label = label;
        }
    }

    pub fn set_outputs(&mut self, outputs: &[Var]) -> Result<(), String> {
        self.check_vars(outputs)?;
        self.outputs = outputs.to_vec();
        Ok(())
    }

    fn check_vars(&self, vars: &[Var]) -> Result<(), String> {
        match vars.iter().find(|&&v| v >= self.types.len()) {
            Some(v) => Err(format!("%{v} is not a value of this graph")),
            None => Ok(()),
        }
    }

    pub fn type_of(&self, var: Var) -> &TensorType {
        &self.types[var]
    }

    pub fn inputs(&self) -> &[Var] {
        &self.inputs
    }

    pub fn nodes(&self) -> &[Node] {
        &self.nodes
    }

    pub fn outputs(&self) -> &[Var] {
        &self.outputs
    }

    pub fn label(&self, node: &Node) -> &'static str {
        if let Some(label) = node.label {
            return label;
        }

        match node.primitive {
            Primitive::Cast { new_dtype } => intern(format!(
                "cast({} -> {})",
                self.types[node.inputs[0]].dtype.full_name(),
                new_dtype.full_name()
            )),
            Primitive::DotGeneral {
                accum_dtype,
                output_dtype,
                ..
            } if accum_dtype != output_dtype => intern(format!(
                "dot_general{FUSION_SEPARATOR}cast({} -> {})",
                accum_dtype.full_name(),
                output_dtype.full_name()
            )),
            ref p => p.name(),
        }
    }
}

impl fmt::Display for Graph {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let typed = |v: Var| format!("%{v}:{}", self.types[v]);

        let names = |vars: &[Var]| {
            let names: Vec<String> = vars.iter().map(|v| format!("%{v}")).collect();
            names.join(" ")
        };

        let inputs: Vec<String> = self.inputs.iter().map(|&v| typed(v)).collect();
        writeln!(f, "{{ lambda {}. let", inputs.join(" "))?;

        for node in &self.nodes {
            write!(f, "    {} = {}", typed(node.output), node.primitive)?;

            if !node.inputs.is_empty() {
                write!(f, " {}", names(&node.inputs))?;
            }

            writeln!(f)?;
        }

        let outputs: Vec<String> = self.outputs.iter().map(|v| format!("%{v}")).collect();
        write!(f, "  in ({}) }}", outputs.join(", "))
    }
}
