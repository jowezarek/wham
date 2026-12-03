"""
Skip SymPDE's symbolic linearity check of bilinear forms.

When PSYDAC discretizes a bilinear form on a mapped domain, SymPDE pulls the form back to the logical domain
(LogicalExpr) and in doing so creates a new BilinearForm with the default check_linearity=True, even if the original
form was created with check_linearity=False. The linearity check fully expands the pulled-back expression, which for
the mappings and material tensors of the experiments can take tens of seconds per form (in particular in experiment 4).

All bilinear forms in this repository are linear by construction. The check only verifies this symbolically and does
not change any assembled matrix or computed result. The timings reported in the paper were measured without it.

"""
import inspect

from sympde.expr import BilinearForm

__all__ = ('skip_sympde_linearity_check',)


def skip_sympde_linearity_check():
    """
    Set the default of check_linearity in sympde.expr.BilinearForm to False.

    Explicitly passing check_linearity=True still performs the check.

    """
    new        = BilinearForm.__new__
    names      = [p.name for p in inspect.signature(new).parameters.values() if p.default is not inspect.Parameter.empty]
    defaults   = list(new.__defaults__)
    assert len(names) == len(defaults) and 'check_linearity' in names, \
        'Unexpected signature of sympde.expr.BilinearForm.__new__'
    defaults[names.index('check_linearity')] = False
    new.__defaults__ = tuple(defaults)
