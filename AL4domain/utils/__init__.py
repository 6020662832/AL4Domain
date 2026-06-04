from .combination import (make_linear_combination, make_product,
                          make_query_strategy)
from .selection import multi_argmax, weighted_random
from .validation import check_class_labels, check_class_proba

__all__ = [
    'make_linear_combination', 'make_product', 'make_query_strategy',
    'multi_argmax', 'weighted_random',
    'check_class_labels', 'check_class_proba'
]
