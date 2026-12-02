from types import SimpleNamespace

import huggingface_hub

import pimm
from pimm.export import api


class FakeHub:
    def list_models(self, filter, author):
        assert filter == "pimm" and author == "DeepLearnPhysics"
        return [SimpleNamespace(id=f"DeepLearnPhysics/{name}") for name in ("panda-v2.pilarnet-m", "Panda-Base")]

    def list_repo_refs(self, repo):
        return SimpleNamespace(tags=[SimpleNamespace(name="k100"), SimpleNamespace(name="04-of-40")])


def test_list_models_filters_names_and_lists_revisions_loadable_by_from_pretrained(monkeypatch, tmp_path):
    monkeypatch.setattr(huggingface_hub, "HfApi", FakeHub)
    assert pimm.list_models() == ["DeepLearnPhysics/Panda-Base", "DeepLearnPhysics/panda-v2.pilarnet-m"]
    names = pimm.list_models("panda-v2*", include_revisions=True)
    assert names == ["DeepLearnPhysics/panda-v2.pilarnet-m", "DeepLearnPhysics/panda-v2.pilarnet-m@04-of-40",
                     "DeepLearnPhysics/panda-v2.pilarnet-m@k100"]

    calls = []
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda **kw: calls.append(kw) or str(tmp_path))
    api._resolve_pretrained_path(names[1], cache_dir=tmp_path)
    assert (calls[0]["repo_id"], calls[0]["revision"]) == ("DeepLearnPhysics/panda-v2.pilarnet-m", "04-of-40")
