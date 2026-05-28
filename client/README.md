# client 模块关系图

`client/` 是 VectorGallery 的检索、索引、Web 和 CLI 侧应用包。它不直接加载大模型，而是通过 HTTP 调用 `server/` 中的多模态模型服务，并通过 Qdrant 保存和查询向量。

## 模块总览

```mermaid
flowchart LR
    User["用户 / 调用方"] --> CLI["app.main\nCLI 命令入口"]
    User --> Web["app.web_app\nFlask Web 接口"]
    LegacyCLI["main.py\n兼容 CLI 包装"] --> CLI
    LegacyWeb["run_web.py\n兼容 Web 包装"] --> WebRunner["app.run_web\nWeb 启动脚本"]
    WebRunner --> Web

    CLI --> Indexer["core.indexer\nImageIndexer"]
    CLI --> SearchEngine["core.search_engine\nSearchEngine"]
    CLI --> ImageProcessor["processing.image_processor\nImageProcessor"]
    CLI --> ModelClient["adapters.model_client\nMultimodalModelClient"]
    CLI --> QdrantManager["adapters.qdrant_manager\nQdrantManager"]

    Web --> SearchEngine
    Web --> Templates["templates/index.html\nWeb 页面模板"]
    Web --> ThumbnailCache["thumbnails/\n运行时缩略图缓存"]

    Indexer --> ImageProcessor
    Indexer --> CoverGroupParser["processing.cover_group_parser\nCoverGroup.cfg 解析"]
    Indexer --> ModelClient
    Indexer --> QdrantManager

    SearchEngine --> ModelClient
    SearchEngine --> QdrantManager

    ModelClient --> ModelServer["server FastAPI\n/embedding/text\n/embedding/image"]
    QdrantManager --> Qdrant[("Qdrant\nimage_search 集合")]

    Config["config.Config\n运行配置"] -.-> CLI
    Config -.-> Web
    Config -.-> WebRunner
    Config -.-> Indexer
    Config -.-> SearchEngine
    Config -.-> ImageProcessor
    Config -.-> ModelClient
    Config -.-> QdrantManager
```

## 索引流程

```mermaid
flowchart TD
    Start(["开始索引"]) --> Entry["CLI: python -m client.app.main index"]
    Entry --> Indexer["ImageIndexer.index_images"]
    Indexer --> ResolveCfg["解析 CoverGroup.cfg 路径"]
    ResolveCfg --> ParseCfg["cover_group_parser.build_group_bbox_map"]
    Indexer --> Scan["ImageProcessor.scan_image_directory"]
    Scan --> Validate["ImageProcessor.batch_validate_images"]
    Validate --> ModelCheck["MultimodalModelClient.test_connection"]
    ModelCheck --> EnsureCollection["QdrantManager.ensure_collection_exists"]
    EnsureCollection --> BatchLoop{"逐批处理有效图片"}
    BatchLoop --> EncodeImage["MultimodalModelClient.encode_image"]
    EncodeImage --> ModelAPI["模型服务 /embedding/image"]
    ModelAPI --> BuildPoint["构建 Qdrant PointStruct\n向量 + 图片元数据 + bbox 元数据"]
    ParseCfg --> BuildPoint
    BuildPoint --> Upsert["QdrantManager.insert_points"]
    Upsert --> Qdrant[("Qdrant image_search")]
    Qdrant --> Done(["索引完成"])
```

## 搜索流程

```mermaid
flowchart TD
    Start(["开始搜索"]) --> Entry{"入口类型"}
    Entry --> CLI["CLI: search-text / search-image / search-multimodal"]
    Entry --> Web["Web: POST /search"]

    CLI --> SearchEngine["SearchEngine.advanced_search"]
    Web --> BuildParams["web_app.build_search_params"]
    BuildParams --> SearchEngine

    SearchEngine --> QueryType{"查询内容"}
    QueryType -->|"文本"| TextEmbedding["MultimodalModelClient.encode_text"]
    QueryType -->|"图片路径"| ImagePathEmbedding["MultimodalModelClient.encode_image"]
    QueryType -->|"图片字节"| ImageBytesEmbedding["MultimodalModelClient.encode_image_from_bytes"]
    QueryType -->|"图文"| LateFusion["search_multimodal_late_fusion"]

    TextEmbedding --> TextAPI["模型服务 /embedding/text"]
    ImagePathEmbedding --> ImageAPI["模型服务 /embedding/image"]
    ImageBytesEmbedding --> ImageAPI

    TextAPI --> VectorSearch["QdrantManager.search_by_vector"]
    ImageAPI --> VectorSearch
    LateFusion --> TextEmbedding
    LateFusion --> ImagePathEmbedding
    LateFusion --> ImageBytesEmbedding
    LateFusion --> Merge["RRF 或 weighted 晚融合"]

    VectorSearch --> Qdrant[("Qdrant image_search")]
    Qdrant --> Calibrate["分位数校准\nraw_score / calibrated_score / similarity_level"]
    Merge --> Calibrate
    Calibrate --> SizeFilter["尺寸过滤与重排\ntarget_width / target_height / bbox"]
    SizeFilter --> Format["格式化结果"]
    Format --> Response["CLI 输出或 Web JSON 响应"]
```

## 主要模块职责

| 模块 | 职责 |
|---|---|
| `app/main.py` | CLI 主入口，负责解析命令并调用索引、搜索、信息查询等能力。 |
| `app/run_web.py` | Web 启动脚本，负责加载 Flask app、打印运行配置并启动服务。 |
| `app/web_app.py` | Flask Web 应用，提供 `/search`、`/thumbnail`、`/image/<path>`、`/health` 等接口。 |
| `core/indexer.py` | 索引编排：扫描图片、调用模型生成 embedding、附加元数据并写入 Qdrant。 |
| `core/search_engine.py` | 搜索编排：文本/图片/图文融合检索、分数校准、尺寸过滤与结果格式化。 |
| `adapters/model_client.py` | 模型服务 HTTP 客户端，调用 `/embedding/text` 与 `/embedding/image`。 |
| `adapters/qdrant_manager.py` | Qdrant 适配层，负责集合创建、插入、查询、统计和删除。 |
| `processing/image_processor.py` | 图片扫描、格式校验、元数据读取和稳定 `image_id` 生成。 |
| `processing/cover_group_parser.py` | 解析 `CoverGroup.cfg`，计算 cover group 的 bbox 宽高。 |
| `config.py` | 集中保存 Qdrant、模型服务、图片目录、搜索参数和尺寸过滤参数。 |
| `templates/` | Flask Web 页面模板。 |
| `scripts/` | 示例、诊断和快速测试脚本。 |
| `tests/` | client 侧单元测试和显式 opt-in 的集成测试。 |

## 运行边界

```mermaid
flowchart LR
    Client["client 包\nWeb / CLI / 索引 / 搜索"] -->|"HTTP embedding 请求"| Server["server 包\nFastAPI + cn_clip"]
    Client -->|"向量写入与检索"| Qdrant[("Qdrant 向量库")]
    Server -->|"返回 512 维向量"| Client
    Qdrant -->|"返回相似图片 payload"| Client
```

**Validation Status**: Mermaid validation was attempted with `validate_mermaid.ps1`, but the local Mermaid CLI environment is missing Chrome headless shell, so rendering validation could not complete in this session.
