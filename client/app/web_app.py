import os
import urllib.parse

from flask import Flask, abort, jsonify, render_template, request, send_file
from PIL import Image

from client.config import Config
from client.core.search_engine import SearchEngine

CLIENT_DIR = os.path.dirname(os.path.dirname(__file__))
TEMPLATE_DIR = os.path.join(CLIENT_DIR, "templates")
THUMBNAIL_CACHE_DIR = os.path.join(CLIENT_DIR, "thumbnails")

app = Flask(__name__, template_folder=TEMPLATE_DIR)

# 初始化搜索引擎
search_engine = SearchEngine()

os.makedirs(THUMBNAIL_CACHE_DIR, exist_ok=True)

# 图片路径映射表（picid -> 实际路径）
picid_to_path = {}
ALLOWED_IMAGE_EXTENSIONS = Config.SUPPORTED_IMAGE_FORMATS


def parse_int_param(value, default, min_value=None, max_value=None):
    """解析整数参数并裁剪范围"""
    try:
        parsed = int(value)
    except (ValueError, TypeError):
        parsed = default

    if min_value is not None:
        parsed = max(min_value, parsed)
    if max_value is not None:
        parsed = min(max_value, parsed)
    return parsed


def parse_float_param(value, default, min_value=None, max_value=None):
    """解析浮点参数并裁剪范围"""
    try:
        parsed = float(value)
    except (ValueError, TypeError):
        parsed = default

    if min_value is not None:
        parsed = max(min_value, parsed)
    if max_value is not None:
        parsed = min(max_value, parsed)
    return parsed


def build_search_params(raw_data):
    """构建统一搜索参数"""
    params = {
        "top_k": parse_int_param(raw_data.get("top_k"), Config.DEFAULT_TOP_K, 1, 100),
        "threshold": parse_float_param(
            raw_data.get("threshold"), Config.SIMILARITY_THRESHOLD, 0.0, 1.0
        ),
        "fusion_method": (raw_data.get("fusion_method") or Config.SEARCH_FUSION_METHOD).lower(),
        "text_weight": parse_float_param(
            raw_data.get("text_weight"), Config.SEARCH_TEXT_WEIGHT, 0.0, 1.0
        ),
        "image_weight": parse_float_param(
            raw_data.get("image_weight"), Config.SEARCH_IMAGE_WEIGHT, 0.0, 1.0
        ),
        "rrf_k": parse_int_param(raw_data.get("rrf_k"), Config.SEARCH_RRF_K, 1, 500),
        "candidate_multiplier": parse_int_param(
            raw_data.get("candidate_multiplier"), Config.SEARCH_CANDIDATE_MULTIPLIER, 1, 20
        ),
        "target_width": parse_int_param(raw_data.get("target_width"), 0, 0, 10000),
        "target_height": parse_int_param(raw_data.get("target_height"), 0, 0, 10000),
        "size_tolerance": parse_float_param(
            raw_data.get("size_tolerance"), Config.SIZE_TOLERANCE, 0.0, 10000.0
        ),
        "semantic_weight": parse_float_param(
            raw_data.get("semantic_weight"), Config.SEARCH_SEMANTIC_WEIGHT, 0.0, 1.0
        ),
        "size_weight": parse_float_param(
            raw_data.get("size_weight"), Config.SEARCH_SIZE_WEIGHT, 0.0, 1.0
        ),
    }

    if params["fusion_method"] not in {"rrf", "weighted"}:
        params["fusion_method"] = Config.SEARCH_FUSION_METHOD

    return params


def format_results_for_response(results):
    """统一格式化搜索结果"""
    formatted_results = []

    for result in results:
        if "payload" in result:
            payload = result.get("payload", {}) or {}
            path = payload.get("image_path", "")
            score = float(result.get("score", 0.0))
            raw_score = float(result.get("raw_score", score))
            calibrated_score = result.get("calibrated_score")
            similarity_level = result.get("similarity_level")
            score_gap = result.get("score_gap")
            raw_text_score = result.get("raw_text_score")
            raw_image_score = result.get("raw_image_score")
        else:
            payload = {}
            path = result.get("image_path", result.get("path", ""))
            score = float(result.get("similarity_score", result.get("score", 0.0)))
            raw_score = float(result.get("raw_score", score))
            calibrated_score = result.get("calibrated_score")
            similarity_level = result.get("similarity_level")
            score_gap = result.get("score_gap")
            raw_text_score = result.get("raw_text_score")
            raw_image_score = result.get("raw_image_score")

        if path and not os.path.isabs(path):
            path = os.path.abspath(path)

        picid = register_image_path(path)

        formatted_results.append(
            {
                "path": path,
                "picid": picid,
                "score": score,
                "raw_score": raw_score,
                "calibrated_score": calibrated_score,
                "similarity_level": similarity_level,
                "score_gap": score_gap,
                "raw_text_score": raw_text_score,
                "raw_image_score": raw_image_score,
                "size_score": result.get("size_score"),
                "final_score": result.get("final_score"),
                "bbox_width": payload.get("bbox_width"),
                "bbox_height": payload.get("bbox_height"),
                "filename": os.path.basename(path),
            }
        )

    return formatted_results


def create_thumbnail(image_path, size=(200, 150)):
    """创建图片缩略图"""
    try:
        # 生成缓存文件名
        cache_filename = f"{hash(image_path)}_{size[0]}x{size[1]}.jpg"
        cache_path = os.path.join(THUMBNAIL_CACHE_DIR, cache_filename)

        # 如果缓存存在且原图较新，则重新生成
        if os.path.exists(cache_path):
            cache_mtime = os.path.getmtime(cache_path)
            original_mtime = os.path.getmtime(image_path)
            if cache_mtime > original_mtime:
                return cache_path

        # 打开图片并创建缩略图
        with Image.open(image_path) as img:
            # 转换为RGB模式（处理RGBA等格式）
            if img.mode in ("RGBA", "LA", "P"):
                img = img.convert("RGB")

            # 创建缩略图，保持宽高比
            img.thumbnail(size, Image.Resampling.LANCZOS)

            # 创建指定尺寸的背景（白色）
            background = Image.new("RGB", size, (255, 255, 255))

            # 计算居中位置
            position = ((size[0] - img.width) // 2, (size[1] - img.height) // 2)

            # 粘贴缩略图到背景上
            background.paste(img, position)

            # 保存缩略图
            background.save(cache_path, "JPEG", quality=85)

        return cache_path
    except Exception as e:
        print(f"创建缩略图失败: {image_path}, 错误: {e}")
        return None


def get_picid_for_path(image_path):
    """为图片路径生成唯一picid"""
    # 使用路径的hash作为picid
    return str(abs(hash(image_path)))


def register_image_path(image_path):
    """注册图片路径，返回picid"""
    picid = get_picid_for_path(image_path)
    picid_to_path[picid] = image_path
    return picid


@app.route("/")
def index():
    """主页"""
    return render_template("index.html")


@app.route("/search", methods=["POST"])
def search():
    """搜索接口"""
    try:
        search_type = "text"
        query = ""

        if request.is_json:
            data = request.get_json(silent=True) or {}
            query = (data.get("query") or "").strip()
            params = build_search_params(data)

            if not query:
                return jsonify({"error": "请输入搜索关键词"}), 400

            results = search_engine.search_by_text(
                query,
                top_k=params["top_k"],
                score_threshold=params["threshold"],
                target_width=params["target_width"],
                target_height=params["target_height"],
                size_tolerance=params["size_tolerance"],
                semantic_weight=params["semantic_weight"],
                size_weight=params["size_weight"],
            )
        else:
            form_data = request.form.to_dict(flat=True)
            params = build_search_params(form_data)
            query = (form_data.get("query") or "").strip()
            image_file = request.files.get("image")
            has_image = bool(image_file and image_file.filename)

            if has_image:
                file_ext = os.path.splitext(image_file.filename)[1].lower()
                if file_ext not in ALLOWED_IMAGE_EXTENSIONS:
                    return jsonify({"error": "不支持的图片格式"}), 400

                image_bytes = image_file.read()
                if not image_bytes:
                    return jsonify({"error": "图片内容为空"}), 400

                if query:
                    search_type = "multimodal"
                    results = search_engine.search_multimodal_late_fusion(
                        query_text=query,
                        image_data=image_bytes,
                        top_k=params["top_k"],
                        score_threshold=params["threshold"],
                        fusion_method=params["fusion_method"],
                        text_weight=params["text_weight"],
                        image_weight=params["image_weight"],
                        rrf_k=params["rrf_k"],
                        candidate_multiplier=params["candidate_multiplier"],
                        target_width=params["target_width"],
                        target_height=params["target_height"],
                        size_tolerance=params["size_tolerance"],
                        semantic_weight=params["semantic_weight"],
                        size_weight=params["size_weight"],
                    )
                else:
                    search_type = "image"
                    results = search_engine.search_by_image_data(
                        image_data=image_bytes,
                        top_k=params["top_k"],
                        score_threshold=params["threshold"],
                        target_width=params["target_width"],
                        target_height=params["target_height"],
                        size_tolerance=params["size_tolerance"],
                        semantic_weight=params["semantic_weight"],
                        size_weight=params["size_weight"],
                    )
            elif query:
                results = search_engine.search_by_text(
                    query,
                    top_k=params["top_k"],
                    score_threshold=params["threshold"],
                    target_width=params["target_width"],
                    target_height=params["target_height"],
                    size_tolerance=params["size_tolerance"],
                    semantic_weight=params["semantic_weight"],
                    size_weight=params["size_weight"],
                )
            else:
                return jsonify({"error": "请提供搜索文本或图片"}), 400

        formatted_results = format_results_for_response(results)

        return jsonify(
            {
                "query": query,
                "search_type": search_type,
                "fusion_meta": {
                    "fusion_method": params["fusion_method"],
                    "text_weight": params["text_weight"],
                    "image_weight": params["image_weight"],
                    "rrf_k": params["rrf_k"],
                },
                "results": formatted_results,
                "size_filtered": (
                    len(results) == 0
                    and params["size_weight"] > 0
                    and params["size_tolerance"] > 0
                    and (params["target_width"] > 0 or params["target_height"] > 0)
                ),
            }
        )

    except Exception as e:
        print(f"搜索错误: {e}")
        return jsonify({"error": f"搜索失败: {str(e)}"}), 500


@app.route("/thumbnail")
def thumbnail():
    """提供缩略图，通过picid参数"""
    try:
        picid = request.args.get("picid")
        if not picid:
            abort(400)  # 缺少picid参数

        # 从映射表获取图片路径
        if picid not in picid_to_path:
            abort(404)  # picid不存在

        image_path = picid_to_path[picid]

        # 确保路径是绝对路径
        if not os.path.isabs(image_path):
            image_path = os.path.abspath(image_path)

        if not os.path.exists(image_path):
            abort(404)  # 文件不存在

        # 检查文件是否为图片格式
        file_ext = os.path.splitext(image_path)[1].lower()
        if file_ext not in ALLOWED_IMAGE_EXTENSIONS:
            abort(403)  # 不允许的文件类型

        # 检查原图分辨率
        try:
            with Image.open(image_path) as img:
                width, height = img.size
                # 如果分辨率大于512x512，则生成缩略图
                if width > 512 or height > 512:
                    thumbnail_path = create_thumbnail(image_path)
                    if not thumbnail_path:
                        abort(500)  # 缩略图生成失败
                    return send_file(thumbnail_path, mimetype="image/jpeg")
                else:
                    # 分辨率不大于512x512，直接返回原图
                    return send_file(image_path)
        except Exception as e:
            print(f"读取图片信息失败: {e}")
            abort(500)

    except Exception as e:
        print(f"缩略图错误: {e}")
        abort(500)


@app.route("/image/<path:image_path>")
def original_image(image_path):
    """提供原始图片"""
    try:
        # 解码URL路径
        decoded_path = urllib.parse.unquote(image_path)

        # 允许访问任意本地路径文件
        # 安全检查：确保是绝对路径且文件存在
        if not os.path.isabs(decoded_path):
            decoded_path = os.path.abspath(decoded_path)

        if not os.path.exists(decoded_path):
            abort(404)  # 文件不存在

        # 检查文件是否为图片格式
        file_ext = os.path.splitext(decoded_path)[1].lower()
        if file_ext not in ALLOWED_IMAGE_EXTENSIONS:
            abort(403)  # 不允许的文件类型

        return send_file(decoded_path)

    except Exception as e:
        print(f"图片访问错误: {e}")
        abort(500)


@app.route("/health")
def health():
    """健康检查接口"""
    try:
        # 测试搜索引擎连接
        is_healthy = search_engine.model_client.test_connection()
        return jsonify(
            {"status": "healthy" if is_healthy else "unhealthy", "model_connection": is_healthy}
        )
    except Exception as e:
        return jsonify({"status": "unhealthy", "error": str(e)}), 500


if __name__ == "__main__":
    print("启动图片搜索Web服务...")
    print(f"图片目录: {Config.IMAGE_DIR}")
    print(f"多模态服务器: {Config.MULTIMODAL_SERVER_URL}")
    print("访问地址: http://localhost:5000")

    app.run(host="0.0.0.0", port=5000, debug=True)
