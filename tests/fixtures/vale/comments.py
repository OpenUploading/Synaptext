"""Compares a measured value with the published one."""

# The run was reproduced. [expect: Terms]
LABEL = "reproduced"  # a string literal is code


def label():
    """Return the label that the lead chose. [expect: Process]"""
    return LABEL


def describe():
    """Describe the label.

    The second line of a docstring is still prose: it was reproduced. [expect: Terms]
    A code span such as `bench reproduce` is code.
    """
    # So is `verdict::owner()` in a comment.
    return LABEL
