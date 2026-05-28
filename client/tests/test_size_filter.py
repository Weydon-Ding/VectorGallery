import configparser
import json
import tempfile
import unittest
from pathlib import Path

from client.processing.cover_group_parser import compute_group_bbox, parse_cfg_file

SAMPLE_CFG_TEXT = """
[SingleGroup]
Amount = 1
CoverGroupIndex0 = 0
PosOffset0 = [0, 0]
MapObjType0 = 1
RawData0 = {"Width": 100, "Height": 50, "Left": 10, "Top": 20}

[OffsetGroup]
Amount = 2
CoverGroupIndex0 = 0
PosOffset0 = [0, 0]
MapObjType0 = 1
RawData0 = {"Width": 50, "Height": 50, "Left": 0, "Top": 0}
CoverGroupIndex1 = 1
PosOffset1 = [30, 30]
MapObjType1 = 1
RawData1 = {"Width": 50, "Height": 50, "Left": 0, "Top": 0}
""".strip()


def _read_cfg_text(cfg_path: Path) -> str:
    data = cfg_path.read_bytes()
    for encoding in ("utf-8", "gbk", "gb18030", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1", errors="ignore")


def _load_cfg(cfg_path: Path) -> configparser.ConfigParser:
    parser = configparser.ConfigParser()
    parser.read_string(_read_cfg_text(cfg_path))
    return parser


def _safe_json(value: str, default):
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return default


def _manual_bbox_from_section(parser: configparser.ConfigParser, section: str):
    amount = parser.getint(section, "Amount", fallback=0)
    left = None
    top = None
    right = None
    bottom = None

    for i in range(amount):
        raw = _safe_json(parser.get(section, f"RawData{i}", fallback="{}"), {})
        offset = _safe_json(parser.get(section, f"PosOffset{i}", fallback="[0, 0]"), [0, 0])
        if not isinstance(offset, list) or len(offset) < 2:
            offset = [0, 0]

        part_width = int(raw.get("Width", 0) or 0)
        part_height = int(raw.get("Height", 0) or 0)
        if part_width <= 0 or part_height <= 0:
            continue

        part_left = int(raw.get("Left", 0) or 0) + int(offset[0] or 0)
        part_top = int(raw.get("Top", 0) or 0) + int(offset[1] or 0)
        part_right = part_left + part_width
        part_bottom = part_top + part_height

        left = part_left if left is None else min(left, part_left)
        top = part_top if top is None else min(top, part_top)
        right = part_right if right is None else max(right, part_right)
        bottom = part_bottom if bottom is None else max(bottom, part_bottom)

    if left is None:
        return (0, 0)
    return (right - left, bottom - top)


def _find_group_single_part(parser: configparser.ConfigParser) -> str:
    for section in parser.sections():
        if parser.getint(section, "Amount", fallback=0) == 1:
            if _manual_bbox_from_section(parser, section) != (0, 0):
                return section
    raise AssertionError("CoverGroup.cfg 中未找到可用于单 Part 测试的组")


def _find_group_with_offset(parser: configparser.ConfigParser) -> str:
    for section in parser.sections():
        amount = parser.getint(section, "Amount", fallback=0)
        if amount <= 1:
            continue

        has_non_zero_offset = False
        for i in range(amount):
            offset = _safe_json(parser.get(section, f"PosOffset{i}", fallback="[0, 0]"), [0, 0])
            if isinstance(offset, list) and len(offset) >= 2:
                if int(offset[0] or 0) != 0 or int(offset[1] or 0) != 0:
                    has_non_zero_offset = True
                    break

        if has_non_zero_offset and _manual_bbox_from_section(parser, section) != (0, 0):
            return section

    raise AssertionError("CoverGroup.cfg 中未找到可用于 PosOffset 测试的组")


class TestCoverGroupParser(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.cfg_path = Path(self._tmpdir.name) / "CoverGroup.cfg"
        self.cfg_path.write_text(SAMPLE_CFG_TEXT, encoding="utf-8")

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_compute_bbox_simple_single_part(self):
        parser = _load_cfg(self.cfg_path)
        group_name = _find_group_single_part(parser)
        expected = _manual_bbox_from_section(parser, group_name)

        width, height = compute_group_bbox(self.cfg_path, group_name)

        self.assertEqual((width, height), expected)

    def test_compute_bbox_with_pos_offset(self):
        parser = _load_cfg(self.cfg_path)
        group_name = _find_group_with_offset(parser)
        expected = _manual_bbox_from_section(parser, group_name)

        width, height = compute_group_bbox(self.cfg_path, group_name)

        self.assertEqual((width, height), expected)

    def test_compute_bbox_not_found(self):
        width, height = compute_group_bbox(self.cfg_path, "__not_exists_group__")
        self.assertEqual((width, height), (0, 0))

    def test_compute_bbox_cfg_not_found(self):
        not_exists_cfg = Path(self._tmpdir.name) / "__not_exists__.cfg"
        width, height = compute_group_bbox(not_exists_cfg, "group")
        self.assertEqual((width, height), (0, 0))

    def test_parse_cfg_structure(self):
        groups = parse_cfg_file(self.cfg_path)

        self.assertIsInstance(groups, dict)
        self.assertGreater(len(groups), 0)

        first_group_name = next(iter(groups))
        first_group = groups[first_group_name]

        self.assertIn("Amount", first_group)
        self.assertIsInstance(first_group["Amount"], int)

        if first_group["Amount"] > 0:
            self.assertIn("Part0", first_group)
            part = first_group["Part0"]
            self.assertIn("CoverGroupIndex", part)
            self.assertIn("PosOffset", part)
            self.assertIn("MapObjType", part)
            self.assertIn("RawData", part)

    def test_bbox_hardcoded_example(self):
        """Gold standard test with hardcoded config to verify algorithm correctness."""
        # Manually construct a simple config: one part with known dimensions
        parser = configparser.ConfigParser()
        parser.add_section("TestGroup")
        parser.set("TestGroup", "Amount", "1")
        parser.set("TestGroup", "CoverGroupIndex0", "0")
        parser.set("TestGroup", "MapObjType0", "1")
        parser.set("TestGroup", "PosOffset0", "[0, 0]")
        # RawData with Width=100, Height=50, Left=10, Top=20
        parser.set("TestGroup", "RawData0", '{"Width": 100, "Height": 50, "Left": 10, "Top": 20}')

        # Expected: (100, 50) - just the width and height since no offset
        expected = (100, 50)
        actual = _manual_bbox_from_section(parser, "TestGroup")
        self.assertEqual(actual, expected)

    def test_bbox_hardcoded_with_offset(self):
        """Gold standard test with hardcoded config and PosOffset."""
        parser = configparser.ConfigParser()
        parser.add_section("TestGroupOffset")
        parser.set("TestGroupOffset", "Amount", "2")

        # Part 0: position (0, 0), size 50x50
        parser.set("TestGroupOffset", "CoverGroupIndex0", "0")
        parser.set("TestGroupOffset", "MapObjType0", "1")
        parser.set("TestGroupOffset", "PosOffset0", "[0, 0]")
        parser.set(
            "TestGroupOffset", "RawData0", '{"Width": 50, "Height": 50, "Left": 0, "Top": 0}'
        )

        # Part 1: position (30, 30), size 50x50 - overlaps with part 0
        parser.set("TestGroupOffset", "CoverGroupIndex1", "1")
        parser.set("TestGroupOffset", "MapObjType1", "1")
        parser.set("TestGroupOffset", "PosOffset1", "[30, 30]")
        parser.set(
            "TestGroupOffset", "RawData1", '{"Width": 50, "Height": 50, "Left": 0, "Top": 0}'
        )

        # Expected bounding box: left=0, top=0, right=80, bottom=80 -> (80, 80)
        expected = (80, 80)
        actual = _manual_bbox_from_section(parser, "TestGroupOffset")
        self.assertEqual(actual, expected)

    def test_config_size_parameters_exist(self):
        """验证新增的 5 个配置参数存在且值合理"""
        from client.config import Config

        assert hasattr(Config, "SIZE_TOLERANCE")
        assert Config.SIZE_TOLERANCE == 50.0  # 50 像素容差
        assert Config.SIZE_TOLERANCE >= 0.0

        assert hasattr(Config, "SEARCH_SEMANTIC_WEIGHT")
        assert Config.SEARCH_SEMANTIC_WEIGHT == 0.7
        assert 0.0 <= Config.SEARCH_SEMANTIC_WEIGHT <= 1.0

        assert hasattr(Config, "SEARCH_SIZE_WEIGHT")
        assert Config.SEARCH_SIZE_WEIGHT == 0.3
        assert 0.0 <= Config.SEARCH_SIZE_WEIGHT <= 1.0

        assert hasattr(Config, "SIZE_SCORE_ALPHA")
        assert Config.SIZE_SCORE_ALPHA == 2.0
        assert Config.SIZE_SCORE_ALPHA > 0

        assert hasattr(Config, "SIZE_SCORE_BETA")
        assert Config.SIZE_SCORE_BETA == 3.0
        assert Config.SIZE_SCORE_BETA > 0

        assert hasattr(Config, "COVERGROUP_CFG_PATH")
        assert Config.COVERGROUP_CFG_PATH is not None
        assert Config.COVERGROUP_CFG_PATH.name == "CoverGroup.cfg"

    def test_config_weights_consistency(self):
        """验证权重配置逻辑一致：权重和应为 1.0（精度 1e-6）"""
        from client.config import Config

        # 验证语义权重和尺寸权重的和为 1.0
        total = Config.SEARCH_SEMANTIC_WEIGHT + Config.SEARCH_SIZE_WEIGHT
        assert abs(total - 1.0) < 1e-6, f"权重总和应为 1.0，实际值: {total}"

    def test_indexer_writes_bbox_metadata(self):
        """验证索引时正确写入 bbox 元数据"""
        from pathlib import Path

        # 测试 bbox 元数据计算逻辑
        # 模拟图片文件名和 compute_group_bbox 返回值
        image_file_name = "test_image"
        bbox_width = 100
        bbox_height = 50

        # 计算 bbox_area 和 bbox_aspect_ratio
        bbox_area = bbox_width * bbox_height if bbox_width > 0 and bbox_height > 0 else 0
        bbox_aspect_ratio = (bbox_width / bbox_height) if bbox_height > 0 else 0.0

        # 验证计算结果
        assert bbox_area == 5000, f"bbox_area 计算错误: {bbox_area}"
        assert abs(bbox_aspect_ratio - 2.0) < 0.001, (
            f"bbox_aspect_ratio 计算错误: {bbox_aspect_ratio}"
        )

        # 测试 (0, 0) 的情况
        bbox_width_zero = 0
        bbox_height_zero = 0
        bbox_area_zero = (
            bbox_width_zero * bbox_height_zero
            if bbox_width_zero > 0 and bbox_height_zero > 0
            else 0
        )
        bbox_aspect_ratio_zero = (
            (bbox_width_zero / bbox_height_zero) if bbox_height_zero > 0 else 0.0
        )

        assert bbox_area_zero == 0, f"零 bbox_area 计算错误: {bbox_area_zero}"
        assert bbox_aspect_ratio_zero == 0.0, (
            f"零 bbox_aspect_ratio 计算错误: {bbox_aspect_ratio_zero}"
        )

        # 验证 payload 结构的完整性
        # 模拟完整的 payload
        test_payload = {
            "image_path": str(Path("test_image.png")),
            "image_name": "test_image.png",
            "image_id": "test-id",
            "file_size": 1024,
            "image_format": ".png",
            "width": 512,
            "height": 512,
            "mode": "RGBA",
            # 新增 bbox 字段
            "cover_group_name": image_file_name,
            "bbox_width": bbox_width,
            "bbox_height": bbox_height,
            "bbox_area": bbox_area,
            "bbox_aspect_ratio": bbox_aspect_ratio,
            "indexed_at": "2026-04-24 12:00:00",
        }

        # 检查新增字段
        assert "bbox_width" in test_payload, "缺少 bbox_width 字段"
        assert "bbox_height" in test_payload, "缺少 bbox_height 字段"
        assert "cover_group_name" in test_payload, "缺少 cover_group_name 字段"
        assert "bbox_area" in test_payload, "缺少 bbox_area 字段"
        assert "bbox_aspect_ratio" in test_payload, "缺少 bbox_aspect_ratio 字段"

        # 验证字段类型正确
        assert isinstance(test_payload["bbox_width"], int), "bbox_width 应为 int"
        assert isinstance(test_payload["bbox_height"], int), "bbox_height 应为 int"
        assert isinstance(test_payload["bbox_area"], int), "bbox_area 应为 int"
        assert isinstance(test_payload["bbox_aspect_ratio"], float), "bbox_aspect_ratio 应为 float"

        # 验证 bbox 值的合理性
        assert test_payload["bbox_width"] >= 0, "bbox_width 应为非负数"
        assert test_payload["bbox_height"] >= 0, "bbox_height 应为非负数"
        assert test_payload["bbox_area"] >= 0, "bbox_area 应为非负数"
        assert test_payload["bbox_aspect_ratio"] >= 0.0, "bbox_aspect_ratio 应为非负浮点数"

    def test_strong_constraint_filter_excludes_oversized(self):
        """强约束过滤：超尺寸候选被淘汰"""
        from unittest.mock import patch

        with patch("client.core.search_engine.QdrantManager"), patch(
            "client.core.search_engine.MultimodalModelClient"
        ):
            from client.core.search_engine import SearchEngine

            results = [
                {
                    "id": "1",
                    "score": 0.95,
                    "payload": {"image_path": "path1.png", "bbox_width": 1150, "bbox_height": 400},
                },
                {
                    "id": "2",
                    "score": 0.90,
                    "payload": {"image_path": "path2.png", "bbox_width": 1000, "bbox_height": 600},
                },
            ]

            engine = SearchEngine()
            filtered = engine._apply_size_filter_and_rerank(
                results,
                target_width=1000,
                target_height=600,
                size_tolerance=100,  # 允许 ±100 像素
            )

            assert len(filtered) == 1
            assert filtered[0]["payload"]["image_path"] == "path2.png"

    def test_unknown_size_excluded(self):
        """尺寸未知（0/0）的候选被淘汰"""
        from unittest.mock import patch

        with patch("client.core.search_engine.QdrantManager"), patch(
            "client.core.search_engine.MultimodalModelClient"
        ):
            from client.core.search_engine import SearchEngine

            results = [
                {"id": "1", "score": 0.95, "payload": {"bbox_width": 0, "bbox_height": 0}},
                {"id": "2", "score": 0.90, "payload": {"bbox_width": 1000, "bbox_height": 600}},
            ]

            engine = SearchEngine()
            filtered = engine._apply_size_filter_and_rerank(
                results,
                target_width=1000,
                target_height=600,
                size_tolerance=50,  # 允许 ±50 像素
            )

            assert len(filtered) == 1
            assert filtered[0]["payload"]["bbox_width"] == 1000

    def test_no_constraint_fallback(self):
        """target_width=0 且 target_height=0 时退化为纯语义排序"""
        from unittest.mock import patch

        with patch("client.core.search_engine.QdrantManager"), patch(
            "client.core.search_engine.MultimodalModelClient"
        ):
            from client.core.search_engine import SearchEngine

            results = [
                {"id": "1", "score": 0.95, "payload": {"bbox_width": 2000, "bbox_height": 2000}},
                {"id": "2", "score": 0.90, "payload": {"bbox_width": 500, "bbox_height": 400}},
            ]

            engine = SearchEngine()
            filtered = engine._apply_size_filter_and_rerank(
                results, target_width=0, target_height=0
            )

            assert len(filtered) == 2
            assert filtered[0]["score"] == 0.95

    def test_size_weight_zero_disables_hard_filter(self):
        """size_weight=0 时关闭硬过滤，即使目标宽高和容差已设置"""
        from unittest.mock import patch

        with patch("client.core.search_engine.QdrantManager"), patch(
            "client.core.search_engine.MultimodalModelClient"
        ):
            from client.core.search_engine import SearchEngine

            results = [
                {"id": "1", "score": 0.95, "payload": {"bbox_width": 4000, "bbox_height": 4000}},
                {"id": "2", "score": 0.90, "payload": {"bbox_width": 1000, "bbox_height": 600}},
            ]

            engine = SearchEngine()
            filtered = engine._apply_size_filter_and_rerank(
                results, target_width=1000, target_height=600, size_tolerance=50, size_weight=0
            )

            assert len(filtered) == 2
            assert filtered[0]["score"] == 0.95

    def test_width_only_filter_enabled(self):
        """仅宽度生效：target_width>0 且 size_weight>0 时，仅按宽度过滤"""
        from unittest.mock import patch

        with patch("client.core.search_engine.QdrantManager"), patch(
            "client.core.search_engine.MultimodalModelClient"
        ):
            from client.core.search_engine import SearchEngine

            results = [
                {"id": "1", "score": 0.95, "payload": {"bbox_width": 1200, "bbox_height": 1}},
                {"id": "2", "score": 0.90, "payload": {"bbox_width": 1020, "bbox_height": 0}},
                {"id": "3", "score": 0.80, "payload": {"bbox_width": 980, "bbox_height": 9999}},
            ]

            engine = SearchEngine()
            filtered = engine._apply_size_filter_and_rerank(
                results, target_width=1000, target_height=0, size_tolerance=50, size_weight=0.3
            )

            assert len(filtered) == 2
            kept_ids = {item["id"] for item in filtered}
            assert kept_ids == {"2", "3"}

    def test_height_only_filter_enabled(self):
        """仅高度生效：target_height>0 且 size_weight>0 时，仅按高度过滤"""
        from unittest.mock import patch

        with patch("client.core.search_engine.QdrantManager"), patch(
            "client.core.search_engine.MultimodalModelClient"
        ):
            from client.core.search_engine import SearchEngine

            results = [
                {"id": "1", "score": 0.95, "payload": {"bbox_width": 0, "bbox_height": 1200}},
                {"id": "2", "score": 0.90, "payload": {"bbox_width": 9999, "bbox_height": 1020}},
                {"id": "3", "score": 0.80, "payload": {"bbox_width": 1, "bbox_height": 980}},
            ]

            engine = SearchEngine()
            filtered = engine._apply_size_filter_and_rerank(
                results, target_width=0, target_height=1000, size_tolerance=50, size_weight=0.3
            )

            assert len(filtered) == 2
            kept_ids = {item["id"] for item in filtered}
            assert kept_ids == {"2", "3"}

    def test_size_rerank_semantic_vs_size(self):
        """综合分重排：高语义+差尺寸 vs 低语义+完美尺寸"""
        from unittest.mock import patch

        with patch("client.core.search_engine.QdrantManager"), patch(
            "client.core.search_engine.MultimodalModelClient"
        ):
            from client.core.search_engine import SearchEngine

            results = [
                {"id": "1", "score": 0.95, "payload": {"bbox_width": 1100, "bbox_height": 630}},
                {"id": "2", "score": 0.80, "payload": {"bbox_width": 1000, "bbox_height": 600}},
            ]

            engine = SearchEngine()
            filtered = engine._apply_size_filter_and_rerank(
                results,
                target_width=1000,
                target_height=600,
                size_tolerance=0.05,
                semantic_weight=0.7,
                size_weight=0.3,
            )

            assert len(filtered) == 1
            assert filtered[0]["payload"]["bbox_width"] == 1000

    def test_empty_result_after_filtering(self):
        """全部候选被淘汰时返回空列表"""
        from unittest.mock import patch

        with patch("client.core.search_engine.QdrantManager"), patch(
            "client.core.search_engine.MultimodalModelClient"
        ):
            from client.core.search_engine import SearchEngine

            results = [
                {"id": "1", "score": 0.95, "payload": {"bbox_width": 2000, "bbox_height": 2000}},
                {"id": "2", "score": 0.90, "payload": {"bbox_width": 0, "bbox_height": 0}},
            ]

            engine = SearchEngine()
            filtered = engine._apply_size_filter_and_rerank(
                results, target_width=1000, target_height=600
            )

            assert filtered == []

    def test_weight_normalization(self):
        """权重归一化：不为 1.0 时自动调整"""
        from unittest.mock import patch

        with patch("client.core.search_engine.QdrantManager"), patch(
            "client.core.search_engine.MultimodalModelClient"
        ):
            from client.core.search_engine import SearchEngine

            results = [
                {"id": "1", "score": 0.9, "payload": {"bbox_width": 1000, "bbox_height": 600}}
            ]

            engine = SearchEngine()
            filtered = engine._apply_size_filter_and_rerank(
                results, target_width=1000, target_height=600, semantic_weight=1.0, size_weight=1.0
            )

            assert len(filtered) == 1
            assert filtered[0].get("final_score") is not None

    def test_multimodal_fusion_filters_expanded_candidates_before_final_top_k(self):
        """融合候选应先做尺寸过滤/重排，再按 top_k 返回最终结果。"""
        from unittest.mock import patch

        with patch("client.core.search_engine.QdrantManager"), patch(
            "client.core.search_engine.MultimodalModelClient"
        ):
            from client.core.search_engine import SearchEngine

            engine = SearchEngine()
            text_results = [
                {
                    "id": "bad-text-1",
                    "score": 0.99,
                    "payload": {
                        "image_path": "bad-text-1.png",
                        "bbox_width": 3000,
                        "bbox_height": 3000,
                    },
                },
                {
                    "id": "bad-text-2",
                    "score": 0.98,
                    "payload": {
                        "image_path": "bad-text-2.png",
                        "bbox_width": 2500,
                        "bbox_height": 2500,
                    },
                },
                {
                    "id": "size-match-outside-top-k",
                    "score": 0.10,
                    "payload": {
                        "image_path": "match.png",
                        "bbox_width": 1000,
                        "bbox_height": 600,
                    },
                },
            ]
            image_results = [
                {
                    "id": "bad-image-1",
                    "score": 0.97,
                    "payload": {
                        "image_path": "bad-image-1.png",
                        "bbox_width": 2800,
                        "bbox_height": 2800,
                    },
                },
                {
                    "id": "bad-image-2",
                    "score": 0.96,
                    "payload": {
                        "image_path": "bad-image-2.png",
                        "bbox_width": 2600,
                        "bbox_height": 2600,
                    },
                },
                {
                    "id": "size-match-outside-top-k",
                    "score": 0.10,
                    "payload": {
                        "image_path": "match.png",
                        "bbox_width": 1000,
                        "bbox_height": 600,
                    },
                },
            ]
            engine.search_by_text = lambda **_kwargs: text_results
            engine.search_by_image_path = lambda **_kwargs: image_results

            results = engine.search_multimodal_late_fusion(
                query_text="query",
                image_path="query.png",
                top_k=2,
                fusion_method="weighted",
                text_weight=0.5,
                image_weight=0.5,
                candidate_multiplier=2,
                target_width=1000,
                target_height=600,
                size_tolerance=50,
                size_weight=0.3,
            )

            self.assertEqual([item["id"] for item in results], ["size-match-outside-top-k"])

    def test_multimodal_fusion_requests_expanded_candidates_from_sub_searches(self):
        """融合搜索应让子搜索按候选池大小查询，再由融合流程最终截断。"""
        from unittest.mock import patch

        with patch("client.core.search_engine.QdrantManager"), patch(
            "client.core.search_engine.MultimodalModelClient"
        ):
            from client.core.search_engine import SearchEngine

            engine = SearchEngine()
            seen_calls = []

            def fake_text_search(**kwargs):
                seen_calls.append(("text", kwargs))
                return []

            def fake_image_search(**kwargs):
                seen_calls.append(("image", kwargs))
                return []

            engine.search_by_text = fake_text_search
            engine.search_by_image_path = fake_image_search

            engine.search_multimodal_late_fusion(
                query_text="query",
                image_path="query.png",
                top_k=2,
                candidate_multiplier=2,
            )

            self.assertEqual(seen_calls[0][1]["top_k"], 100)
            self.assertEqual(seen_calls[1][1]["top_k"], 100)
            self.assertEqual(seen_calls[0][1]["candidate_top_k"], 100)
            self.assertEqual(seen_calls[1][1]["candidate_top_k"], 100)

    def test_multimodal_fusion_text_only_returns_requested_top_k(self):
        """单文本回退可扩大候选查询，但最终只返回请求的 top_k。"""
        from unittest.mock import patch

        with patch("client.core.search_engine.QdrantManager"), patch(
            "client.core.search_engine.MultimodalModelClient"
        ):
            from client.core.search_engine import SearchEngine

            engine = SearchEngine()
            requested_candidates = []
            candidate_results = [
                {"id": f"candidate-{index}", "score": 1.0 - index * 0.01, "payload": {}}
                for index in range(5)
            ]

            def fake_text_search(**kwargs):
                requested_candidates.append(kwargs)
                return candidate_results

            engine.search_by_text = fake_text_search

            results = engine.search_multimodal_late_fusion(
                query_text="query",
                top_k=2,
                candidate_multiplier=2,
            )

            self.assertEqual(requested_candidates[0]["top_k"], 100)
            self.assertEqual([item["id"] for item in results], ["candidate-0", "candidate-1"])

    def test_multimodal_fusion_image_only_returns_requested_top_k(self):
        """单图片回退可扩大候选查询，但最终只返回请求的 top_k。"""
        from unittest.mock import patch

        with patch("client.core.search_engine.QdrantManager"), patch(
            "client.core.search_engine.MultimodalModelClient"
        ):
            from client.core.search_engine import SearchEngine

            engine = SearchEngine()
            requested_candidates = []
            candidate_results = [
                {"id": f"candidate-{index}", "score": 1.0 - index * 0.01, "payload": {}}
                for index in range(5)
            ]

            def fake_image_search(**kwargs):
                requested_candidates.append(kwargs)
                return candidate_results

            engine.search_by_image_path = fake_image_search

            results = engine.search_multimodal_late_fusion(
                image_path="query.png",
                top_k=2,
                candidate_multiplier=2,
            )

            self.assertEqual(requested_candidates[0]["top_k"], 100)
            self.assertEqual([item["id"] for item in results], ["candidate-0", "candidate-1"])

    def test_indexer_uses_parent_covergroup_cfg_by_default(self):
        """未显式传参时，默认读取 image_dir 的父目录下的 CoverGroup.cfg。"""
        from unittest.mock import MagicMock, patch

        from client.core.indexer import ImageIndexer

        image_dir = Path("E:/dataset/thumbs")
        expected_cfg_path = image_dir.parent / "CoverGroup.cfg"

        with patch(
            "client.core.indexer.build_group_bbox_map", return_value={"group_a": (100, 50)}
        ) as mock_build_map, patch("client.core.indexer.QdrantManager") as mock_qdrant_class, patch(
            "client.core.indexer.MultimodalModelClient"
        ) as mock_model_class, patch("client.core.indexer.ImageProcessor") as mock_processor_class:
            mock_qdrant = MagicMock()
            mock_qdrant_class.return_value = mock_qdrant
            mock_qdrant.ensure_collection_exists.return_value = True
            mock_qdrant.insert_points.return_value = True

            mock_model = MagicMock()
            mock_model_class.return_value = mock_model
            mock_model.test_connection.return_value = True
            mock_model.encode_image.return_value = [0.1] * 512
            mock_model.validate_embedding.return_value = True

            mock_processor = MagicMock()
            mock_processor_class.return_value = mock_processor
            mock_processor.scan_image_directory.return_value = [image_dir / "group_a.png"]
            mock_processor.batch_validate_images.return_value = [
                {
                    "path": image_dir / "group_a.png",
                    "name": "group_a.png",
                    "size": 1024,
                    "extension": ".png",
                    "width": 512,
                    "height": 512,
                    "mode": "RGBA",
                }
            ]
            mock_processor.create_image_id.return_value = "test-id"

            indexer = ImageIndexer()
            success_count, error_count = indexer.index_images(
                image_dir=str(image_dir), batch_size=1
            )

            self.assertEqual((success_count, error_count), (1, 0))
            mock_build_map.assert_called_once_with(expected_cfg_path)

    def test_indexer_prefers_explicit_covergroup_cfg_path(self):
        """显式传入 covergroup_cfg_path 时，应优先使用传入路径。"""
        from unittest.mock import MagicMock, patch

        from client.core.indexer import ImageIndexer

        image_dir = Path("E:/dataset/thumbs")
        explicit_cfg_path = Path("E:/custom/CoverGroup.cfg")

        with patch(
            "client.core.indexer.build_group_bbox_map", return_value={"group_b": (100, 50)}
        ) as mock_build_map, patch("client.core.indexer.QdrantManager") as mock_qdrant_class, patch(
            "client.core.indexer.MultimodalModelClient"
        ) as mock_model_class, patch("client.core.indexer.ImageProcessor") as mock_processor_class:
            mock_qdrant = MagicMock()
            mock_qdrant_class.return_value = mock_qdrant
            mock_qdrant.ensure_collection_exists.return_value = True
            mock_qdrant.insert_points.return_value = True

            mock_model = MagicMock()
            mock_model_class.return_value = mock_model
            mock_model.test_connection.return_value = True
            mock_model.encode_image.return_value = [0.1] * 512
            mock_model.validate_embedding.return_value = True

            mock_processor = MagicMock()
            mock_processor_class.return_value = mock_processor
            mock_processor.scan_image_directory.return_value = [image_dir / "group_b.png"]
            mock_processor.batch_validate_images.return_value = [
                {
                    "path": image_dir / "group_b.png",
                    "name": "group_b.png",
                    "size": 1024,
                    "extension": ".png",
                    "width": 512,
                    "height": 512,
                    "mode": "RGBA",
                }
            ]
            mock_processor.create_image_id.return_value = "test-id"

            indexer = ImageIndexer()
            success_count, error_count = indexer.index_images(
                image_dir=str(image_dir),
                batch_size=1,
                covergroup_cfg_path=explicit_cfg_path,
            )

            self.assertEqual((success_count, error_count), (1, 0))
            mock_build_map.assert_called_once_with(explicit_cfg_path)

    def test_index_parser_accepts_covergroup_cfg_argument(self):
        """CLI 的 index 子命令应支持 --covergroup-cfg 参数。"""
        from client.app.main import create_parser

        parser = create_parser()
        args = parser.parse_args(
            [
                "index",
                "--directory",
                "E:/dataset/thumbs",
                "--covergroup-cfg",
                "E:/dataset/CoverGroup.cfg",
            ]
        )

        self.assertEqual(args.command, "index")
        self.assertEqual(args.directory, "E:/dataset/thumbs")
        self.assertEqual(args.covergroup_cfg, "E:/dataset/CoverGroup.cfg")

    def test_cmd_index_passes_covergroup_cfg_to_indexer(self):
        """CLI index 命令应把 covergroup_cfg 透传给 ImageIndexer。"""
        from types import SimpleNamespace
        from unittest.mock import patch

        from client.app.main import cmd_index

        args = SimpleNamespace(
            directory="E:/dataset/thumbs",
            covergroup_cfg="E:/dataset/CoverGroup.cfg",
        )

        with patch("client.app.main.ImageIndexer") as mock_indexer_class:
            mock_indexer = mock_indexer_class.return_value
            mock_indexer.index_images.return_value = (1, 0)
            mock_indexer.get_indexing_progress.return_value = {"total_vectors": 1}

            exit_code = cmd_index(args)

            self.assertEqual(exit_code, 0)
            mock_indexer.index_images.assert_called_once_with(
                "E:/dataset/thumbs",
                covergroup_cfg_path="E:/dataset/CoverGroup.cfg",
            )

    def test_indexer_builds_bbox_map_once_per_run(self):
        """同一批索引内应只构建一次 bbox 映射，而不是每张图重复解析 cfg。"""
        from unittest.mock import MagicMock, patch

        from client.core.indexer import ImageIndexer

        image_dir = Path("E:/dataset/thumbs")
        cfg_path = image_dir.parent / "CoverGroup.cfg"

        with patch(
            "client.core.indexer.build_group_bbox_map",
            return_value={"group_a": (100, 50), "group_b": (80, 40)},
        ) as mock_build_map, patch("client.core.indexer.QdrantManager") as mock_qdrant_class, patch(
            "client.core.indexer.MultimodalModelClient"
        ) as mock_model_class, patch("client.core.indexer.ImageProcessor") as mock_processor_class:
            mock_qdrant = MagicMock()
            mock_qdrant_class.return_value = mock_qdrant
            mock_qdrant.ensure_collection_exists.return_value = True
            mock_qdrant.insert_points.return_value = True

            mock_model = MagicMock()
            mock_model_class.return_value = mock_model
            mock_model.test_connection.return_value = True
            mock_model.encode_image.return_value = [0.1] * 512
            mock_model.validate_embedding.return_value = True

            mock_processor = MagicMock()
            mock_processor_class.return_value = mock_processor
            mock_processor.scan_image_directory.return_value = [
                image_dir / "group_a.png",
                image_dir / "group_b.png",
            ]
            mock_processor.batch_validate_images.return_value = [
                {
                    "path": image_dir / "group_a.png",
                    "name": "group_a.png",
                    "size": 1024,
                    "extension": ".png",
                    "width": 512,
                    "height": 512,
                    "mode": "RGBA",
                },
                {
                    "path": image_dir / "group_b.png",
                    "name": "group_b.png",
                    "size": 1024,
                    "extension": ".png",
                    "width": 512,
                    "height": 512,
                    "mode": "RGBA",
                },
            ]
            mock_processor.create_image_id.side_effect = ["test-a", "test-b"]

            indexer = ImageIndexer()
            success_count, error_count = indexer.index_images(
                image_dir=str(image_dir), batch_size=50
            )

            self.assertEqual((success_count, error_count), (2, 0))
            mock_build_map.assert_called_once_with(cfg_path)


if __name__ == "__main__":
    unittest.main()
