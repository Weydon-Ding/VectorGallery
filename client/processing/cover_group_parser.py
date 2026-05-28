import configparser
import json
import logging
from pathlib import Path
from typing import Dict, Tuple

logger = logging.getLogger(__name__)


def _read_cfg_text(cfg_path: Path) -> str:
    data = cfg_path.read_bytes()
    for encoding in ("utf-8", "gbk", "gb18030", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1", errors="ignore")


def _parse_json_field(value: str, default):
    try:
        return json.loads(value)
    except (json.JSONDecodeError, TypeError):
        return default


def parse_cfg_file(cfg_path: Path) -> Dict[str, Dict]:
    """Parse CoverGroup.cfg file and extract group data.

    Args:
        cfg_path: Path to CoverGroup.cfg file

    Returns:
        Dictionary of groups with their parts and metadata
    """
    groups: Dict[str, Dict] = {}

    if not cfg_path.exists():
        logger.warning("CoverGroup.cfg not found: %s", cfg_path)
        return groups

    try:
        parser = configparser.ConfigParser()
        parser.read_string(_read_cfg_text(cfg_path))

        for section in parser.sections():
            try:
                group_data: Dict[str, Dict] = {
                    "Amount": parser.getint(section, "Amount", fallback=0)
                }
                amount = group_data["Amount"]

                for i in range(amount):
                    try:
                        part = {
                            "CoverGroupIndex": parser.get(
                                section, f"CoverGroupIndex{i}", fallback=""
                            ),
                            "PosOffset": _parse_json_field(
                                parser.get(section, f"PosOffset{i}", fallback="[0, 0]"),
                                [0, 0],
                            ),
                            "MapObjType": parser.getint(section, f"MapObjType{i}", fallback=0),
                            "RawData": _parse_json_field(
                                parser.get(section, f"RawData{i}", fallback="{}"),
                                {},
                            ),
                        }
                        group_data[f"Part{i}"] = part
                    except (ValueError, KeyError) as e:
                        logger.debug(f"Error parsing Part{i} in section {section}: {e}")
                        continue

                groups[section] = group_data
            except (ValueError, KeyError) as e:
                logger.debug(f"Error parsing section {section}: {e}")
                continue

    except (IOError, OSError) as e:
        logger.warning(f"File I/O error reading CoverGroup.cfg: {e}")
    except configparser.Error as e:
        logger.warning(f"ConfigParser error parsing CoverGroup.cfg: {e}")
    except Exception as exc:
        logger.error(f"Unexpected error parsing CoverGroup.cfg: {exc}")

    return groups


def build_group_bbox_map(cfg_path: Path) -> Dict[str, Tuple[int, int]]:
    """Parse CoverGroup.cfg once and build bbox map for all groups."""
    groups = parse_cfg_file(cfg_path)
    bbox_map: Dict[str, Tuple[int, int]] = {}

    for group_name, group in groups.items():
        amount = int(group.get("Amount", 0) or 0)
        if amount <= 0:
            bbox_map[group_name] = (0, 0)
            continue

        min_left = None
        min_top = None
        max_right = None
        max_bottom = None

        for i in range(amount):
            part = group.get(f"Part{i}", {})
            raw = part.get("RawData", {}) or {}
            offset = part.get("PosOffset", [0, 0]) or [0, 0]

            if not isinstance(raw, dict):
                raw = {}
            if not isinstance(offset, list) or len(offset) < 2:
                offset = [0, 0]

            try:
                width = int(raw.get("Width", 0) or 0)
            except (TypeError, ValueError):
                width = 0

            try:
                height = int(raw.get("Height", 0) or 0)
            except (TypeError, ValueError):
                height = 0

            if width <= 0 or height <= 0:
                continue

            try:
                left = int(raw.get("Left", 0) or 0) + int(offset[0] or 0)
            except (TypeError, ValueError):
                left = int(offset[0] or 0)

            try:
                top = int(raw.get("Top", 0) or 0) + int(offset[1] or 0)
            except (TypeError, ValueError):
                top = int(offset[1] or 0)

            right = left + width
            bottom = top + height

            min_left = left if min_left is None else min(min_left, left)
            min_top = top if min_top is None else min(min_top, top)
            max_right = right if max_right is None else max(max_right, right)
            max_bottom = bottom if max_bottom is None else max(max_bottom, bottom)

        if min_left is None:
            bbox_map[group_name] = (0, 0)
        else:
            bbox_map[group_name] = (int(max_right - min_left), int(max_bottom - min_top))

    return bbox_map


def compute_group_bbox(cfg_path: Path, group_name: str) -> Tuple[int, int]:
    """Compute bounding box dimensions for a cover group.

    Args:
        cfg_path: Path to CoverGroup.cfg file
        group_name: Name of the group section

    Returns:
        Tuple of (width, height) or (0, 0) if not found or invalid
    """
    return build_group_bbox_map(cfg_path).get(group_name, (0, 0))
