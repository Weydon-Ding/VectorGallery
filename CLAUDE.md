# CLAUDE.md

本文件是 Claude Code 在 VectorGallery 仓库中的工作指南。面向用户的说明、计划、总结和报告默认使用中文；代码、命令、路径、配置键、API 名称和错误信息保留原文。

## 1. 项目定位

VectorGallery 是一个 Python 本地多模态图片向量检索系统，不是 Node 项目，也不是前后端分离项目。

运行链路：

```text
Flask Web UI / CLI
  -> client 业务层
  -> FastAPI cn_clip 模型服务
  -> Qdrant 向量数据库
```

核心事实：

- `client/` 负责 Web、CLI、索引、检索、Qdrant 访问和模型服务 HTTP 调用。
- `server/` 负责加载 `cn_clip` `ViT-B-16`，提供文本/图片 embedding 接口。
- Qdrant 存储 512 维 cosine 向量和图片 metadata payload。
- 图文搜索采用晚融合：文本和图片分别检索，再按 `rrf` 或 `weighted` 合并。
- 不要把文本向量和图片向量提前融合成单个查询向量，除非明确要重构检索算法。

## 2. 常用命令

### 安装依赖

```bash
pip install -r client/requirements.txt
pip install -r server/requirements.txt
pip install -r requirements-dev.txt
```

### Docker Compose 启动

```bash
docker compose up -d --build
```

容器内索引：

```bash
docker compose exec client-web python -m client.app.main index --directory /data/images
```

停止服务：

```bash
docker compose down
```

删除持久化数据时才使用：

```bash
docker compose down -v
```

### 本地 Python 启动

先启动 Qdrant：

```bash
docker run -p 6333:6333 -p 6334:6334 qdrant/qdrant:v1.12.5
```

再从 `server/` 目录启动模型服务：

```bash
cd server
uvicorn server:app --host 0.0.0.0 --port 8000
```

Windows：

```bat
cd server
run.bat
```

启动 Web：

```bash
python -m client.app.run_web
```

访问：

```text
http://localhost:5000
```

### CLI

优先使用包入口：

```bash
python -m client.app.main info
python -m client.app.main index
python -m client.app.main index --directory /path/to/images
python -m client.app.main index --directory /path/to/images --covergroup-cfg /path/to/CoverGroup.cfg
python -m client.app.main search-text "猫咪"
python -m client.app.main search-image /path/to/query/image.jpg
python -m client.app.main search-multimodal --image /path/to/query/image.jpg --query "红色跑车"
```

重要行为：`client.app.main.main()` 会先检查 Qdrant 和模型 API，再解析命令。因此即使运行帮助命令，也可能因为 `127.0.0.1:6333` 或 `127.0.0.1:8000` 不可用而失败。

## 3. 测试与质量检查

默认测试：

```bash
python -m pytest
```

单个测试：

```bash
python -m pytest client/tests/test_size_filter.py
python -m pytest client/tests/test_size_filter.py::TestCoverGroupParser::test_parse_cfg_structure
python -m unittest client.tests.test_size_filter.TestCoverGroupParser.test_parse_cfg_structure
```

兼容 unittest discovery：

```bash
python -m unittest discover -s client/tests -p "test*.py"
```

代码检查和格式化：

```bash
python -m ruff check .
python -m ruff format .
```

注意：

- `python -m client.app.main test` 不是完整测试套件，只是项目自定义诊断/性能测试路径。
- `client/tests/test_index_command.py` 是 opt-in 集成测试，未设置环境变量时会跳过。
- 如果全仓库 ruff 报出大量历史问题，不要混入功能变更，应单独清理。

## 4. 关键源码

| 路径 | 作用 |
|---|---|
| `client/app/web_app.py` | Flask 路由：`/search`、`/thumbnail`、`/image/<path>`、`/health` |
| `client/app/main.py` | CLI 入口：索引、搜索、信息查询、自定义 test 命令 |
| `client/app/run_web.py` | Web 启动脚本 |
| `client/core/indexer.py` | 扫描图片、调用模型服务、组装 payload、写入 Qdrant |
| `client/core/search_engine.py` | 文本/图片/图文检索、分数校准、尺寸过滤与重排 |
| `client/adapters/model_client.py` | 调用模型服务 `/embedding/text` 和 `/embedding/image` |
| `client/adapters/qdrant_manager.py` | Qdrant 集合创建、插入、搜索、统计和删除 |
| `client/processing/image_processor.py` | 图片扫描、格式校验、metadata 提取、`image_id` 创建 |
| `client/processing/cover_group_parser.py` | 解析 `CoverGroup.cfg`，计算 bbox 宽高 |
| `client/config.py` | Qdrant、模型服务、图片目录、搜索参数和尺寸过滤参数 |
| `server/server.py` | FastAPI 模型服务，加载 `cn_clip` 并返回 embedding |

## 5. 索引与搜索规则

### 索引流程

```text
CLI index / ImageIndexer
  -> 确定图片目录和 CoverGroup.cfg
  -> ImageProcessor 扫描并校验图片
  -> MultimodalModelClient 上传图片到 server /embedding/image
  -> server 返回归一化 512 维 cn_clip 向量
  -> ImageIndexer 构建 Qdrant PointStruct payload
  -> QdrantManager 写入 image_search 集合
```

索引 payload 包含图片路径、文件名、`image_id`、文件大小、图片格式、原始宽高、cover group 名称、bbox 宽高/面积/宽高比和索引时间。

Qdrant point id 是随机 UUID；`image_id` 只是 payload metadata。重复索引同一图片目录不会自动去重，可能产生重复 point。

### 搜索流程

```text
Web / CLI search
  -> SearchEngine
  -> MultimodalModelClient 获取文本或图片 embedding
  -> QdrantManager 执行 cosine 向量检索
  -> SearchEngine 按当前结果列表做分位数分数校准
  -> 可选 bbox 尺寸过滤和重排
  -> 返回 Web / CLI 格式化结果
```

结果中可能出现：

- `raw_score`
- `calibrated_score`
- `similarity_level`
- `score_gap`
- `bbox_width`
- `bbox_height`
- `size_score`
- `final_score`

## 6. CoverGroup 和尺寸过滤

`CoverGroup.cfg` 是项目扩展。索引时，`ImageIndexer` 解析它并把 bbox metadata 写入 Qdrant payload；搜索时，`SearchEngine._apply_size_filter_and_rerank` 可按 `target_width` / `target_height` 强过滤候选，并结合语义分和尺寸分重排。

路径规则：

1. 显式传入 `--covergroup-cfg` / `covergroup_cfg_path` 时，使用该路径。
2. 未显式传入时，使用 `图片目录的父目录/CoverGroup.cfg`。
3. 只有底层路径解析没有显式 cfg 且没有图片目录时，才使用 `Config.COVERGROUP_CFG_PATH`。

如果解析失败，索引器会记录警告并继续索引，bbox metadata 为空或为 0。

默认尺寸参数来自 `client/config.py`：

- `SIZE_TOLERANCE = 50.0`
- `SEARCH_SEMANTIC_WEIGHT = 0.7`
- `SEARCH_SIZE_WEIGHT = 0.3`
- `SIZE_SCORE_ALPHA = 2.0`
- `SIZE_SCORE_BETA = 3.0`

## 7. 修改规则

✅ 必须做：

- 写代码时遵循周围代码风格和注释密度。
- 改 CLI 示例时，用 `python -m client.app.main`，不要优先使用兼容包装脚本。
- 改默认配置时，同步检查 `README.md`、`CLAUDE.md` 和 `docker-compose.yml`。
- 改索引逻辑时注意重复索引不会自动去重这一现状。
- 改 Web 文件访问、缩略图或本地路径暴露逻辑时，额外关注安全边界。
- README 示例必须匹配 `client/config.py` 当前默认值。

⚠️ 修改前先确认：

- 模型加载方式、模型缓存路径、模型资产管理方式。
- Qdrant collection schema、向量维度、距离度量。
- 索引去重策略。
- `/image/<path>`、`/thumbnail` 等本地文件访问边界。
- Docker Compose volume、端口、服务名和环境变量。
- 大规模重构 `client/` 与 `server/` 的职责边界。

🚫 禁止做：

- 不要提交 `client/thumbnails/`、`__pycache__/`、`.pyc`、`.pytest_cache/`、`.ruff_cache/`。
- 不要提交 `*.pt` 模型权重。
- 不要提交 Qdrant volume 数据。
- 不要读取或提交 `.env`、密钥、token、私钥、凭据文件。
- 不要把本项目误改成 Node 前后端分离结构。
- 不要在无明确需求时改模型加载和模型下载逻辑。
- 不要绕过测试失败或把失败测试改成跳过，除非用户明确要求并说明原因。

## 8. 运行配置默认值

以 `client/config.py` 为准：

- Qdrant host：`127.0.0.1`
- Qdrant port：`6333`
- collection：`image_search`
- vector size：`512`
- model API：`http://127.0.0.1:8000`
- image directory：`E:\TEST`
- default top-k：`20`
- similarity threshold：`0.4`
- multimodal fusion：`rrf`
- RRF k：`60`
- candidate multiplier：`5`
- min candidate k：`100`
- size tolerance：`50.0` pixels
- semantic/size weights：`0.7` / `0.3`

## 9. Web/API 注意事项

浏览器直接调用 `/search`：

- JSON request：文本搜索。
- form-data 同时包含 image 和 text：图文晚融合搜索。
- form-data 只有 image：图片搜索。
- form-data 只有 text：文本搜索。

搜索结果会注册进程内 `picid -> image_path` 映射供 `/thumbnail?picid=...` 使用；该映射不持久化，服务重启后失效。缩略图缓存写入 `client/thumbnails/`。

`/image/<path>` 会返回本地存在且扩展名允许的图片文件。将 Flask app 暴露到不可信网络前，应增加路径范围限制或访问控制。
