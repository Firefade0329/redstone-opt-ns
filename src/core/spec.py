"""Task specifications (YAML), physics configuration and the UNSAT report schema."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .types import BlockType, Coord

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PHYSICS = REPO_ROOT / "configs" / "physics_java_1_21.yaml"


class PhysicsConfig(BaseModel):
    """Tunable physics facts. See ``configs/physics_java_1_21.yaml`` and ``docs/PHYSICS.md``."""

    model_config = ConfigDict(frozen=True)

    name: str = "java_1_21"
    conductors: frozenset[BlockType]
    dust_support: frozenset[BlockType]
    diode_support: frozenset[BlockType]
    torch_support: frozenset[BlockType]
    torch_delay_gt: int = 2
    comparator_delay_gt: int = 2
    repeater_delay_gt_per_step: int = 2
    torch_burnout_window_gt: int = 60
    torch_burnout_max_offs: int = 8
    torch_burnout_retry_gt: int = 160

    @field_validator("conductors", "dust_support", "diode_support", "torch_support", mode="before")
    @classmethod
    def _names(cls, v: Any) -> Any:
        return frozenset(BlockType[x] if isinstance(x, str) else BlockType(x) for x in v)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "PhysicsConfig":
        return cls(**yaml.safe_load(Path(path).read_text(encoding="utf-8")))


@lru_cache(maxsize=8)
def load_physics(path: str | None = None) -> PhysicsConfig:
    p = Path(path) if path else DEFAULT_PHYSICS
    if not p.is_absolute() and not p.exists():
        p = REPO_ROOT / p
    return PhysicsConfig.from_yaml(p)


class PortSpec(BaseModel):
    """Where a signal enters or leaves the module.

    How an input at level ``x`` acts, by the block found at ``coord``:

    * DUST            -> the dust is driven directly to at least ``x`` (``direct``)
    * SOLID / TARGET  -> weak power ``x`` (``weak``), or strong power with ``drive_mode="strong"``
    * diodes          -> ``x`` is added to the rear input (``rear_feed``)
    """

    name: str
    coord: Coord
    domain: Literal["binary_15", "analog_15"] = "binary_15"
    drive_mode: Literal["auto", "strong", "weak", "direct", "rear_feed"] = "auto"
    shared_across_slices: bool = False
    #: the signal arrives through a repeater, comparator or torch, so that the wire at an input may carry other signals
    #: too; without it they would flow back into the circuit that drives the input
    behind_diode: bool = False
    allowed_blocks: list[BlockType] | None = None

    @field_validator("allowed_blocks", mode="before")
    @classmethod
    def _names(cls, v: Any) -> Any:
        return None if v is None else [BlockType[x] if isinstance(x, str) else x for x in v]


class PortsSpec(BaseModel):
    inputs: list[PortSpec] = Field(default_factory=list)
    outputs: list[PortSpec] = Field(default_factory=list)


class LatticeSpec(BaseModel):
    type: Literal["none", "lattice_1d", "lattice_2d", "lattice_3d", "ab_tileable_1d"] = "none"
    basis: list[Coord] = Field(default_factory=list)
    bounding_hint: dict[str, int] = Field(default_factory=dict)
    crosstalk_neighbors: list[Coord] = Field(default_factory=list)
    #: directions in which slices may be stacked: rows along x, towers along y
    axes: list[Literal["x", "y"]] = Field(default_factory=lambda: ["x", "y"])
    ab_transform: Literal["mirror_x", "mirror_z", "turn", "shift_half", "none"] = "mirror_x"
    carry_links: list[dict[str, str]] = Field(default_factory=list)

    @model_validator(mode="after")
    def _rank(self) -> "LatticeSpec":
        need = {"none": 0, "lattice_1d": 1, "lattice_2d": 2, "lattice_3d": 3, "ab_tileable_1d": 1}[self.type]
        if len(self.basis) != need:
            raise ValueError(f"lattice type {self.type} needs {need} basis vectors, got {len(self.basis)}")
        return self


class WaveformSpec(BaseModel):
    port: str
    pulse_widths_gt: list[int]
    max_settle_gt: int
    high_value: int = 15
    low_value: int = 0


class TransitionSpec(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    from_state: str = Field(alias="from")
    to_state: str = Field(alias="to")
    input_waveforms: list[WaveformSpec] = Field(default_factory=list)
    static_inputs: dict[str, int] | None = None


class FSMSpec(BaseModel):
    states: list[str]
    hold_inputs: dict[str, int] = Field(default_factory=dict)
    outputs: dict[str, dict[str, int]] = Field(default_factory=dict)
    transitions: list[TransitionSpec] = Field(default_factory=list)
    memory_mode: str = "fixed_point"
    limit_cycle_period: int = 1


class TruthTableRow(BaseModel):
    inputs: dict[str, int]
    outputs: dict[str, int]
    max_settle_gt: int | None = None


class ObjectiveSpec(BaseModel):
    metric: Literal["stack_volume", "max_latency_gt", "component_count"]
    weight: float = 1.0


class CircuitSpec(BaseModel):
    name: str
    mode: Literal["combinational", "cyclic_combinational", "sequential_fsm", "limit_cycle"] = "combinational"
    lattice: LatticeSpec = Field(default_factory=LatticeSpec)
    ports: PortsSpec = Field(default_factory=PortsSpec)
    truth_table: list[TruthTableRow] = Field(default_factory=list)
    fsm: FSMSpec | None = None
    objectives: list[ObjectiveSpec] = Field(default_factory=list)
    max_ticks: int = 40
    allow_cycles: bool = True
    physics_config_path: str = "configs/physics_java_1_21.yaml"

    @model_validator(mode="after")
    def _consistent(self) -> "CircuitSpec":
        if self.mode in ("sequential_fsm", "limit_cycle") and self.fsm is None:
            raise ValueError(f"mode {self.mode} needs an fsm section")
        known = {p.name for p in self.ports.inputs}
        outs = {p.name for p in self.ports.outputs}
        for row in self.truth_table:
            if set(row.inputs) - known or set(row.outputs) - outs:
                raise ValueError(f"truth table row uses unknown ports: {row}")
        return self

    def physics(self) -> PhysicsConfig:
        return load_physics(self.physics_config_path)

    def input(self, name: str) -> PortSpec:
        return next(p for p in self.ports.inputs if p.name == name)

    def output(self, name: str) -> PortSpec:
        return next(p for p in self.ports.outputs if p.name == name)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "CircuitSpec":
        return cls(**yaml.safe_load(Path(path).read_text(encoding="utf-8")))

    def to_yaml(self, path: str | Path) -> None:
        data = self.model_dump(mode="json", by_alias=True, exclude_none=True)
        for p in (*data["ports"]["inputs"], *data["ports"]["outputs"]):
            if "allowed_blocks" in p:
                p["allowed_blocks"] = [BlockType(b).name for b in p["allowed_blocks"]]
        Path(path).write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")


class ConflictItem(BaseModel):
    rule: str
    voxels: list[Coord] = Field(default_factory=list)
    detail: str = ""


class UnsatDiagnosticReport(BaseModel):
    task: str
    status: Literal["UNSAT", "UNKNOWN", "SAT"] = "UNSAT"
    lattice_volume_tested: int | None = None
    conflict_core_summary: list[ConflictItem] = Field(default_factory=list)
    solver_stats: dict[str, float] = Field(default_factory=dict)
