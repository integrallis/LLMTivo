"""Leaving the block must put the class back exactly as it was."""

from __future__ import annotations

from llmtivo import MemoryStore, Mode, Recorder, patched


def _patch_and_restore(target: type, method: str) -> None:
    with patched(target, method, Recorder(MemoryStore(), "t", mode=Mode.RECORD)):
        pass


def test_an_inherited_method_is_not_pinned_on_the_subclass():
    class Base:
        def invoke(self, prompt):
            return prompt

    class Sub(Base):
        pass

    _patch_and_restore(Sub, "invoke")
    assert "invoke" not in Sub.__dict__


def test_a_staticmethod_is_restored():
    class Base:
        @staticmethod
        def invoke(prompt):
            return prompt

    _patch_and_restore(Base, "invoke")
    assert isinstance(Base.__dict__["invoke"], staticmethod)


def test_a_classmethod_is_restored():
    class Base:
        @classmethod
        def create(cls, prompt):
            return cls

    class Sub(Base):
        pass

    _patch_and_restore(Base, "create")
    assert Sub.create("q") is Sub
