from astrokit import _auto_import_all


def __getattr__(name):
    """Load toolbox exports when first requested by attribute or star import."""
    if name.startswith('__') and name != '__all__':
        raise AttributeError(f'module {__name__} has no attribute {name}')
    _auto_import_all(globals(), __name__, __file__)
    try:
        return globals()[name]
    except KeyError:
        raise AttributeError(
            f'module {__name__} has no attribute {name}'
        ) from None
