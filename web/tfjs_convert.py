"""Wrapper de tensorflowjs_converter.

tensorflowjs importa tensorflow_decision_forests siempre, aunque solo lo usa para modelos de
árboles. TFDF no existe para las versiones nuevas de TF, así que se reemplaza por un módulo vacío.
"""
import sys, types

sys.modules.setdefault('tensorflow_decision_forests', types.ModuleType('tensorflow_decision_forests'))
# Lo mismo con el conversor de JAX: necesita jax y aquí no se usa. Se reemplaza solo ese
# submódulo, porque un jax falso rompe a keras, que revisa si jax está instalado.
try:
    import jax.experimental.jax2tf  # noqa: F401
except ImportError:
    _jc = types.ModuleType('tensorflowjs.converters.jax_conversion')
    _jc.convert_jax = None
    sys.modules['tensorflowjs.converters.jax_conversion'] = _jc
from tensorflowjs.converters.converter import pip_main

if __name__ == '__main__':
    sys.exit(pip_main())
