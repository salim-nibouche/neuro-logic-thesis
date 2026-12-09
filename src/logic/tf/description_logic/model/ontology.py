
import tensorflow as tf, inspect

from ...model import (
    _register_nest_alias, 
    TensorModule, TENSOR_MODULE,
    LayerNamespace, LAYER_NAMESPACE
)

from ..ontology import Ontology

class OntologyModule(TensorModule):
    ontology: Ontology = inspect._empty

_register_nest_alias(
    ontology_module=OntologyModule
)

class ONTOLOGY_MODULE(TENSOR_MODULE):
    __meta_base__ = OntologyModule

class OntologyNamespace(LayerNamespace, OntologyModule):
    def _process_nested_arg(self, node, *, ontology=inspect._empty, dtype, **kwargs):
        if ontology is not inspect._empty:
            if isinstance(node, OntologyNamespace):
                if getattr(node, 'ontology', inspect._empty) is inspect._empty:
                    node.ontology = ontology
            if isinstance(node, ONTOLOGY_NAMESPACE):
                node = node.copy()
                if node.get('ontology', inspect._empty) is inspect._empty:
                    node['ontology'] = ontology
        return super()._process_nested_arg(node, ontology=ontology, dtype=dtype, **kwargs)
    def build(self, /, input_shape=None):
        for node in tf.nest.flatten(self._dict):
            if isinstance(node, OntologyNamespace) and getattr(node, 'ontology', inspect._empty) is inspect._empty:
                node.ontology = self.ontology
        super().build(input_shape)

_register_nest_alias(
    ontology_namespace=OntologyNamespace
)

class ONTOLOGY_NAMESPACE(LAYER_NAMESPACE, ONTOLOGY_MODULE):
    __meta_base__ = OntologyNamespace
