"""Synthetic Sri Lankan vehicle registration (plate) and chassis numbers.

Plate formats (sources: Wikipedia "Vehicle registration plates of Sri Lanka";
Sunday Observer 2024-05-05 "why the province is being dropped from number plates";
Sunday Times Business Times 2011-11-20):
  province     WP CAB-1234   2-letter province code + 2-3 series letters + 4 digits (2000-)
  no_province  CAB-1234      the same without the province code (newer plates; province dropped)
  numeric_old  19-1234       pre-2000 numeric series, DD-DDDD
  sri_old      12 ශ්‍රී 3456  Sinhala "Sri" series from 1956 (Sinhala text only; wording needs native review)
Separators vary (hyphen, space, none) so a regex engine sees realistic variants.

Chassis numbers are synthetic: a Japanese frame-number style common for reconditioned imports
("NZE141-6012345") or a 17-character VIN-shaped string (ISO 3779 characters: no I, O, Q).
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass

PROVINCES = ["WP", "CP", "SP", "NP", "EP", "NW", "NC", "UP", "SG"]
SERIES_FIRST = "ABCKLMNPQ"                  # leading series letters seen on SL plates by vehicle class
LETTERS = "ABCDEFGHJKLMNPRSTUVWXYZ"
SRI = "ශ්‍රී"                                  # needs_review (native speaker): Sinhala "Sri" plate letter
FRAME_MODELS = ["NZE141", "KSP130", "NHP10", "ZRE142", "NSP130", "ZVW30", "GP5", "MH55S", "ZE2", "AXVH70",
                "NCP160", "DBA-GK3"]
VIN_CHARS = "ABCDEFGHJKLMNPRSTUVWXYZ0123456789"
VIN_WMI = ["JTD", "JHM", "MA3", "MAT", "MAK", "KMH", "WVW", "LVS"]


@dataclass(frozen=True)
class Vehicle:
    province: str
    series: str
    number: str      # 4 digits
    old_prefix: str  # 2 digits for numeric_old / sri_old
    chassis: str


def vehicle_for(persona_id: str, n: int = 0) -> Vehicle:
    """Vehicle n of a persona, deterministic; own RNG so earlier persona fields never change."""
    rng = random.Random(f"{persona_id}:v2:vehicle:{n}")
    series = rng.choice(SERIES_FIRST) + "".join(rng.choice(LETTERS) for _ in range(rng.choice([1, 2, 2])))
    if rng.random() < 0.6:
        chassis = f"{rng.choice(FRAME_MODELS)}-{rng.randint(0, 9999999):07d}"
    else:
        chassis = rng.choice(VIN_WMI) + "".join(rng.choice(VIN_CHARS) for _ in range(14))
    return Vehicle(province=rng.choice(PROVINCES), series=series, number=f"{rng.randint(1, 9999):04d}",
                   old_prefix=f"{rng.randint(1, 99)}", chassis=chassis)


SEPARATORS = {"dash": "-", "space": " ", "none": ""}
STYLE_WEIGHTS = {"province": 5, "no_province": 3, "numeric_old": 2}


def render_plate(v: Vehicle, rng: random.Random, sinhala: bool = False,
                 style: str | None = None, sep: str | None = None) -> tuple[str, str]:
    """(text, format tag). `sinhala`: the text is Sinhala, so the old "Sri" series may appear (5%)."""
    if style is None:
        style = "sri_old" if sinhala and rng.random() < 0.05 else \
            rng.choices(list(STYLE_WEIGHTS), weights=list(STYLE_WEIGHTS.values()))[0]
    if style == "sri_old":
        return f"{v.old_prefix} {SRI} {v.number}", "vehicle:sri_old"
    sep = sep or rng.choices(list(SEPARATORS), weights=[6, 3, 1])[0]
    s = SEPARATORS[sep]
    if style == "numeric_old":
        return f"{v.old_prefix}{s if s else '-'}{v.number}", f"vehicle:numeric_old_{sep if s else 'dash'}"
    core = f"{v.series}{s}{v.number}"
    if style == "no_province":
        return core, f"vehicle:no_province_{sep}"
    return f"{v.province} {core}", f"vehicle:province_{sep}"


def render_chassis(v: Vehicle) -> tuple[str, str]:
    return v.chassis, "vehicle:chassis_" + ("frame" if "-" in v.chassis else "vin")


# Regex-friendly patterns (also used by the checks)
PLATE_RE = re.compile(
    r"^(?:(?:WP|CP|SP|NP|EP|NW|NC|UP|SG) )?[A-Z]{2,3}[ -]?\d{4}$"   # province / no_province
    r"|^\d{1,2}-\d{4}$|^\d{1,2} \d{4}$"                              # numeric_old
    r"|^\d{1,2} " + SRI + r" \d{4}$")                               # sri_old
CHASSIS_RE = re.compile(r"^[A-Z0-9]{2,6}(?:-[A-Z0-9]{2,5})?-\d{7}$|^[A-HJ-NPR-Z0-9]{17}$")
