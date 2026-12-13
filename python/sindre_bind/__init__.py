"""Python 与 C++ 工具库的惰性加载入口。"""
from importlib import import_module

__version__ = '2.1.0'
__all__ = ['crypto', 'geometry', 'optimization']


def __getattr__(name):
    """按名称加载并缓存公开子模块。
    
    Args:
        name: 模块属性名。
    
    Returns:
        对应子模块。
    
    Raises:
        AttributeError: 名称未导出时。
    """
    if name in __all__:
        module = import_module(f'.{name}', __name__)
        globals()[name] = module
        return module
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


def __dir__():
    """列出包的可访问属性。
    
    Returns:
        排序后的属性名列表。
    """
    return sorted(set(globals()) | set(__all__))
