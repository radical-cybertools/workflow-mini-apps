"""Native screening definition consuming externally deployed services."""

from dataclasses import asdict, dataclass, replace

from screening.agent import Screening
from screening.prompts import NUDGE


@dataclass(frozen=True)
class NativeServices:
    """Serialized Dragon directory descriptor; contains no live process or client."""

    directory: str

    def __post_init__(self):
        if not isinstance(self.directory, str) or not self.directory.strip():
            raise ValueError("NativeServices.directory must be a non-empty descriptor")


class NativeScreening(Screening):
    """Run native tools and import their records into normal screening validation."""

    def __init__(self, *args, services: NativeServices, **kwargs):
        super().__init__(*args, **kwargs)
        if not isinstance(services, NativeServices):
            raise TypeError("services must be NativeServices")
        if self.knobs.think_budget or self.knobs.plan_calls:
            raise ValueError("Native screening supports neither thinking-gain nor notebook tools")
        self.native_services = services
        self._directory = None

    @property
    def directory(self):
        if self._directory is None:
            from dragon.data.ddict import DDict

            self._directory = DDict.attach(self.native_services.directory)
        return self._directory

    def shared_store(self):
        from .tools import native_store

        spec = self.directory["native_store_spec"]
        if not isinstance(spec, str) or not spec.startswith("dragon-native:"):
            raise ValueError("Native screening requires a shared dragon-native: store descriptor")
        return native_store(spec)

    def services(self, run_dir, servers=1):
        """Consume existing native services; start no MCP servers or worker processes."""
        return [], []

    def build(self, pop):
        shared = self.shared_store()
        self.directory["config"] = {
            "store_spec": self.directory["native_store_spec"],
            "bench": asdict(self.knobs),
        }
        agent = super().build(pop)

        def nudge(cid):
            value = shared.get(f"native/record/{cid}", None)
            return None if value is not None and value["report"] is not None else NUDGE

        return replace(agent, tools=[], on_task=None, on_call=None, model_kwargs=None, nudge=nudge)

    def rows(self, pop):
        from .tools import restore_record

        shared = self.shared_store()
        for cid in pop.agent_ids:
            value = shared.get(f"native/record/{cid}", None)
            if value is not None:
                pop.state["records"][cid] = restore_record(value)
                if value["report"] is not None:
                    pop.store.put(f"report/{cid}", value["report"])
        return super().rows(pop)
