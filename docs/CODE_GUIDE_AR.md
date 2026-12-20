# شرح الكود، ملف ملف

هاد الملف بيشرح كود البنشمارك من الصفر: شو عنا، لوين بدنا نوصل، كيف الكود مقسّم، وشو بيعمل كل
ملف وكل دالة مهمة فيه.

الكود مقسّم بنفس طريقة مشروع mini-rag:

- `main.py` هو الباب.
- `controllers/` فيها خطوات الشغل.
- `stores/` فيها مصادر الموديلات والتاسكات، وكل مصدر إله provider، وفي interface وfactory.
- `models/` فيها الـ data objects والـ enums.
- `helpers/` فيها أدوات مساعدة.

---

## الفهرس

1. شو عنا ولوين بدنا نوصل
2. التقسيمة: ليش هيك؟
3. شو بيصير لما تكتب `arbench run`، خطوة خطوة
4. `main.py`: الباب
5. `helpers/`: الإعدادات والمقاييس
6. `models/`: الـ data objects والـ enums
7. `stores/embedding/`: من وين منجيب الموديل
8. `stores/tasks/`: من وين منجيب الامتحان
9. `controllers/`: خطوات الشغل
10. `configs/`: ملفات الإعدادات
11. `tests/`: كيف منتأكد إنو الكود صح
12. شو بيطلع بالآخر (results/)
13. أسئلة بتتكرر

---

## 1. شو عنا ولوين بدنا نوصل

**المشكلة:** بدنا نبني نظام RAG بالعربي. أهم قطعة فيه هي موديل الـ embeddings:

- بيحوّل كل نص لـ vector، يعني قائمة أرقام.
- لما يجي سؤال، منحوّله لـ vector، ومندوّر على المقاطع اللي الـ vector تبعها أقرب إله.

في موديلات كتير، ورهف اختارت 10 منهم. **السؤال: أي واحد أحسن للعربي، وبأي كلفة؟**

**الحل: بنشمارك.** امتحان موحّد:

- **نفس الأسئلة:** نفس الداتا ونفس التاسكات لكل الموديلات.
- **نفس الشروط:** نفس الطول الأقصى، ونفس الـ seed، ونفس الجهاز.
- **نفس طريقة التصحيح:** نفس المقاييس.

**لوين بدنا نوصل:** جدول (leaderboard) بيقلك لكل موديل:

- علامة الجودة بكل قسم من الامتحان، وعلامة نهائية.
- السرعة، والذاكرة، والحجم.
- كل الإعدادات اللي انشغّل فيها، لحتى أي حدا يقدر يعيد التجربة.

**مين بيعمل الشغل التقيل؟** مكتبة **MTEB**، وهي المستعملة بالـ leaderboard العالمي للـ embeddings:

- بتنزّل الداتا العامة.
- بتخلّي الموديل يحوّل النصوص لـ vectors.
- بتدوّر وبتحسب العلامات.

**نحنا كتبنا اللي فوقها:**

| شو أضفنا | وين |
|---|---|
| واجهة وحدة لكل أنواع الموديلات (Hugging Face و API) | `stores/embedding/` |
| الداتا الاصطناعية تبعنا كتاسك جوا MTEB | `stores/tasks/providers/LocalBEIRTaskProvider.py` |
| قياس السرعة والكلفة | `controllers/EfficiencyController.py` |
| حفظ النتائج مع كل الإعدادات | `controllers/EvaluationController.py` |
| الجدول النهائي والأوزان | `controllers/ReportController.py` |
| المقارنة مع سكورات منشورة | `controllers/ValidationController.py` |
| كود مستقل للمقاييس، لنتأكد إنو MTEB صح | `helpers/metrics.py` |

---

## 2. التقسيمة: ليش هيك؟

```
src/arbench/
├── main.py                         ← الباب: بيقرأ الأمر وبينادي الـ controllers
│
├── controllers/                    ← "شو منعمل": خطوات الشغل
│   ├── BaseController.py           ← الأب: الشي المشترك بين كل الـ controllers
│   ├── EvaluationController.py     ← بيشغّل الامتحان وبيحفظ النتائج
│   ├── EfficiencyController.py     ← بيقيس السرعة والذاكرة
│   ├── ReportController.py         ← بيطلع الجدول النهائي
│   └── ValidationController.py     ← بيقارن مع السكورات المنشورة
│
├── stores/                         ← "من وين منجيب": المصادر
│   ├── embedding/                  ← الموديلات
│   │   ├── EmbeddingInterface.py        ← العقد: شو لازم يعمل كل provider
│   │   ├── EmbeddingProviderFactory.py  ← المصنع: بيختار الـ provider الصح
│   │   └── providers/
│   │       ├── MTEBProvider.py                  ← موديل معروف لـ MTEB
│   │       ├── SentenceTransformersProvider.py  ← أي موديل من Hugging Face
│   │       └── OpenAIProvider.py                ← موديل عن طريق API
│   └── tasks/                      ← التاسكات (الامتحان)
│       ├── TaskInterface.py
│       ├── TaskProviderFactory.py
│       └── providers/
│           ├── MTEBTaskProvider.py        ← تاسك عام من MTEB
│           └── LocalBEIRTaskProvider.py   ← الداتا تبعنا من فولدر data/
│
├── models/                         ← "شكل الداتا": data objects
│   ├── TaskSpec.py                 ← وصف تاسك وحدة
│   ├── LoadedModel.py              ← موديل محمّل وجاهز
│   └── enums/                      ← قوائم القيم الثابتة
│       ├── LoaderEnum.py           ← mteb / sentence_transformers / openai
│       ├── TaskSourceEnum.py       ← mteb / local
│       └── DocumentTypeEnum.py     ← query / document
│
└── helpers/                        ← أدوات مساعدة
    ├── config.py                   ← قراءة ملفات الإعدادات
    └── metrics.py                  ← حساب المقاييس بطريقة مستقلة
```

**ليش هالتقسيمة؟** كل فولدر إله سؤال واحد بيجاوب عليه:

| الفولدر | السؤال اللي بيجاوب عليه |
|---|---|
| `controllers/` | شو الخطوات؟ (شغّل، قيس، اعمل جدول، قارن) |
| `stores/` | من وين منجيب الأشيا؟ (موديل من وين؟ تاسك من وين؟) |
| `models/` | شو شكل الداتا اللي بتنتقل بين الملفات؟ |
| `helpers/` | أدوات صغيرة بيحتاجها الكل |

**فكرة الـ Interface والـ Factory والـ Providers** (نفس اللي بـ mini-rag بـ `stores/llm/`):

- **Interface:** "عقد". بيقول: كل provider لازم يكون عنده دالة `load_encoder`. ما فيه شغل حقيقي.
- **Providers:** كل واحد بينفّذ العقد على طريقته. واحد بيحمّل من MTEB، واحد من Hugging Face،
  وواحد من API.
- **Factory:** "مصنع". بتعطيه اسم (`"mteb"` مثلاً)، وبيرجعلك الـ provider الصح.

**الفايدة:** باقي الكود ما بيهمه من وين إجا الموديل. كلهم بيطلعوا بنفس الشكل (`LoadedModel`). وإذا
بدك تضيف نوع جديد (Cohere مثلاً)، بتضيف provider واحد، وسطرين بالـ factory، وسطر بالـ enum، وما
بتلمس شي تاني.

---

## 3. شو بيصير لما تكتب `arbench run`، خطوة خطوة

```
arbench run
   │
   ▼
main.py ─── main()
   │  1. بيقرأ الأمر:   --models, --suites, --tasks, --set
   │  2. بيقرأ الإعدادات:   helpers/config.py → load_config("configs/benchmark.yaml")
   │  3. بيقرأ التاسكات:   configs/tasks.yaml
   │  4. بيختار الموديلات: configs/models.yaml
   │
   ├─► TaskProviderFactory().build_tasks(...)          [stores/tasks]
   │      لكل تاسك: MTEBTaskProvider أو LocalBEIRTaskProvider
   │      ← قائمة TaskSpec
   │
   ├─► EvaluationController(cfg).run_benchmark(models, specs)     [controllers]
   │      لكل موديل → run_model():
   │         a. EmbeddingProviderFactory().load_model(...)   ← LoadedModel   [stores/embedding]
   │         b. mteb.evaluate(...)                           ← العلامات      (مكتبة MTEB)
   │         c. extract_scores(...)                          ← بناخد اللي طلبناه بس
   │         d. EfficiencyController(cfg).run(...)           ← السرعة والذاكرة
   │         e. results/<model>/results.json + scores.csv     ← الحفظ
   │
   └─► ReportController(cfg, tasks_cfg, suites).write()            [controllers]
          ← results/leaderboard.md + summary.csv + scores_all.csv
```

---

## 4. `main.py`: الباب

هاد أول ملف بيشتغل. بـ `pyproject.toml` في سطر بيربط الأمر `arbench` بالدالة `main` بهالملف:

```toml
[project.scripts]
arbench = "arbench.main:main"
```

### `setup_logging()`

```python
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
for name in NOISY_LOGGERS:
    logging.getLogger(name).setLevel(logging.WARNING)
```

- **السطر الأول:** كل رسالة بتنطبع بالشكل `14:05:33 INFO Loading e5-base...`.
- **الحلقة:** المكتبات اللي بتطبع كتير (transformers، huggingface_hub...)، منخليها تطبع بس
  التحذيرات والأخطاء.

### `split_names(text)`

```python
return [x.strip() for x in text.split(",") if x.strip()] if text else None
```

- `--models e5-small,bge-m3` → `["e5-small", "bge-m3"]`.
- إذا ما كتبت شي → `None`، ومعناها "كلهم".

### `select_models(cfg, names)`

- بيقرأ `configs/models.yaml`.
- إذا حددت أسماء بـ `--models`، بيفحص إنها موجودة. إذا غلطت بالاسم، بيوقف فوراً وبيقلك الأسماء
  الصحيحة، بدل ما يشتغل ساعة على ولا شي.

### `selected_suites(cfg, tasks_cfg, names)`

```python
suites = names or cfg.get("suites") or list(tasks_cfg["suites"])
```

`or` بتاخد أول قيمة مش فاضية: اللي كتبته بـ `--suites`، وإلا اللي بـ `benchmark.yaml`، وإلا كل
الأقسام.

### `parse_args(argv)`

بيعرّف الأوامر الأربعة: `run` و`report` و`validate` و`list`، والخيارات تبع كل واحد:

- `--config`: ملف الإعدادات. الافتراضي `configs/benchmark.yaml`، وبـ `validate` بيصير
  `configs/validation.yaml`.
- `--set`: تغيير قيمة لمرة وحدة، مثلاً `--set run.batch_size=8`.
- `--models` و`--suites` و`--tasks`: لتشغّل جزء بس.

### `main(argv)`

بتمشي حسب الأمر:

| الأمر | شو بيعمل |
|---|---|
| `report` | `ReportController(...).write()` بس، من النتائج المحفوظة |
| `list` | بيطبع الموديلات والتاسكات المختارة، وما بيشغّل شي |
| `run` | `build_tasks` ← `run_benchmark` ← `ReportController.write()` |
| `validate` | متل `run` بس بإعدادات الـ validation، وبعدين `ValidationController.compare()`. إذا في سكور برا الحد، بيطلع بكود خطأ `sys.exit(1)` |

**ملاحظة:** الاستيرادات التقيلة (MTEB، torch) جوا الدالة مش فوق الملف. هيك `arbench list` بيشتغل
بثانية، بدل ما يستنى تحميل المكتبات.

---

## 5. `helpers/`: الإعدادات والمقاييس

### `helpers/config.py`

| الدالة | شو بتعمل |
|---|---|
| `read_yaml(path)` | بتقرأ ملف YAML. إذا فيه `extends: other.yaml`، بتبلّش من الملف التاني وبتغيّر بس اللي مكتوب. هيك `validation.yaml` بياخد كل إعدادات `benchmark.yaml` وبيغيّر كم شغلة |
| `deep_merge(base, override)` | بتدمج قاموسين على كل المستويات. مثال: `{"run": {"seed": 42, "batch_size": 32}}` مع `{"run": {"batch_size": 8}}` ← بتغيّر `batch_size` بس، والـ `seed` بيضل |
| `parse_override(text)` | بتحوّل `"run.batch_size=8"` لـ `{"run": {"batch_size": 8}}`. `yaml.safe_load` بتحوّل `"8"` لرقم، و`"true"` لـ True، و`"[dev,test]"` لقائمة |
| `load_config(path, overrides)` | الكل مع بعض: بتقرأ `.env` (المفاتيح)، والـ YAML، وبتطبّق `--set` |
| `resolve_device(name)` | `"auto"` ← `"cuda"` إذا في GPU، وإلا `"mps"` على ماك، وإلا `"cpu"` |

### `helpers/metrics.py`

**ليش موجود إذا MTEB بيحسب كل شي؟** لنتأكد إنو MTEB عم يحسب صح، ولنفهم المقاييس. التستات بتقارنه
مع مكتبتين تانيين (ranx وpytrec_eval)، ومع أرقام MTEB نفسها.

```python
def ranked(scores):
    return [doc for doc, _ in sorted(scores.items(), key=lambda item: (-item[1], item[0]))]
```

بترتب المقاطع من الأعلى علامة للأقل. `-item[1]` معناها تنازلي، و`item[0]` معناها إذا تعادلوا
مننرتب حسب الاسم، لحتى تطلع النتيجة نفسها كل مرة.

`query_metrics(relevant, ranking, k)` بتحسب لسؤال واحد. مثال: المقطع الصح إجا **تاني**:

| المقياس | الحساب | النتيجة |
|---|---|---|
| recall@10 | كم مقطع صح بأول 10 ÷ كم مقطع صح بالكل = 1 ÷ 1 | 1.0 |
| precision@10 | كم مقطع صح بأول 10 ÷ 10 | 0.1 |
| hit_rate@10 | في ولا مقطع صح بأول 10؟ | 1 |
| mrr@10 | 1 ÷ ترتيب أول مقطع صح = 1 ÷ 2 | 0.5 |
| ndcg@10 | (1 ÷ log2(2+1)) ÷ (1 ÷ log2(1+1)) | 0.63 |

`evaluate(qrels, run, ks)` بتعمل نفس الشي لكل الأسئلة، وبتحسب المعدل، وبتسمّي النتائج متل MTEB:
`ndcg_at_10`، `recall_at_5`...

---

## 6. `models/`: الـ data objects والـ enums

### `models/TaskSpec.py`

```python
@dataclass
class TaskSpec:
    suite: str          # القسم: "arabic_retrieval"
    name: str           # اسم التاسك: "MIRACLRetrievalHardNegatives"
    main_metric: str    # العلامة الرئيسية: "ndcg_at_10"
    task: object        # كائن التاسك تبع MTEB، اللي فعلياً بينشغّل
    subsets: list|None  # أي لغات: ["ar"]
    splits: list|None   # أي أجزاء: ["dev"]
    source: str         # "mteb" أو "local"
    notes: dict         # معلومات إضافية: description, review_csv, selected_with...
```

`@dataclass` بتولّد `__init__` لحالها. هو بس "صندوق" بيحمل معلومات تاسك وحدة من `tasks.yaml`.

### `models/LoadedModel.py`

```python
@dataclass
class LoadedModel:
    spec: dict        # سطر الموديل من models.yaml
    mteb_model: Any   # الكائن اللي MTEB بيقيّمه
    info: dict        # كل الإعدادات اللي بتنحفظ مع النتائج
```

- **`encode(texts, kind, batch_size)`:** بتحوّل نصوص عادية لـ vectors. منستعملها بقياس السرعة
  بس، لأنه بالتقييم MTEB بينادي الموديل لحاله.
  - `kind` بيكون `"query"` أو `"document"`، لأنه في موديلات بتحط بادئة مختلفة لكل نوع (e5 مثلاً:
    `query: ` و`passage: `).
  - بتمرق النصوص من نفس الـ dataloader تبع MTEB، لحتى ينطبق نفس الـ prompt متل بالتقييم بالزبط.
- **`efficiency_task_metadata()`:** وصف تاسك وهمية من نوع Retrieval. منحتاجها لأنه الموديل بيسأل
  "أي نوع تاسك هي؟" ليختار الـ prompt المناسب.
- **`slug(name)`:** بيحوّل اسم الموديل لاسم فولدر آمن: `intfloat/e5` ← `intfloat__e5`.

### `models/enums/`

القيم الثابتة بمكان واحد، بدل ما نكتب `"mteb"` كنص بعشرين محل ونغلط بحرف:

```python
class LoaderEnum(Enum):
    MTEB = "mteb"
    SENTENCE_TRANSFORMERS = "sentence_transformers"
    OPENAI = "openai"
```

---

## 7. `stores/embedding/`: من وين منجيب الموديل

### `EmbeddingInterface.py`: العقد

```python
class EmbeddingInterface(ABC):
    @abstractmethod
    def load_encoder(self, spec, run_cfg, device): ...
```

`ABC` و`@abstractmethod` معناهم: أي class بيورث من هاد لازم يكتب `load_encoder`، وإلا Python
بيرفض ينشئه.

### `providers/`: التلاتة

| الملف | متى منستعمله | شو بيعمل |
|---|---|---|
| `MTEBProvider.py` | موديل MTEB بيعرفه (e5، bge...) | `mteb.get_model(name, revision)`، وبياخد الـ prompts والإعدادات اللي MTEB مسجلها، نفس الـ leaderboard العالمي |
| `SentenceTransformersProvider.py` | أي موديل من Hugging Face | `SentenceTransformerEncoderWrapper(...)` مع الـ prompts اللي كتبتها بـ `models.yaml` |
| `OpenAIProvider.py` | موديل API | `OpenAIEncoder`: بيبعت النصوص دفعات، مع حد للطلبات بالدقيقة، وبيعمل normalize للـ vectors |

**`OpenAIEncoder` من جوا:**

- **`_wait()`:** إذا الحد 60 طلب بالدقيقة، بيستنى ثانية بين كل طلبين. نفس فكرة الـ RateLimiter
  بالتاسك الثاني.
- **`embed(texts)`:** بيقسم النصوص دفعات من 64، وبيبعت كل دفعة. `sorted(... d.index)` لأنه الـ API
  ممكن يرجّع النتائج بترتيب مختلف. وبالآخر بيقسم كل vector على طوله، ليصير طوله 1.
- **`encode(...)`:** هي اللي MTEB بيناديها. بتحط البادئة (prompt) حسب نوع النص، وبتنادي `embed`.

### `EmbeddingProviderFactory.py`: المصنع

```python
def create(self, loader):
    if loader == LoaderEnum.MTEB.value: return MTEBProvider()
    if loader == LoaderEnum.SENTENCE_TRANSFORMERS.value: return SentenceTransformersProvider()
    if loader == LoaderEnum.OPENAI.value: return OpenAIProvider()
    raise ValueError(...)
```

`load_model(spec, run_cfg, device)` أهم دالة هون، وبتعمل نفس الشي لكل موديل:

1. `self.create(loader).load_encoder(...)`: بتجيب الموديل من الـ provider الصح.
2. `apply_max_length(st_model, cap)`: إذا الموديل بيقبل 8192 توكن والحد عنا 512، بتنزّله لـ 512.
   هيك كل الموديلات بتشوف نفس طول النص، وهاد من شروط العدل.
3. بتعبّي `info`: الاسم، والـ revision، والـ prompts، والطول، والـ dimension، وnormalize أو لأ،
   ودالة التشابه، وعلى شو تدرّب، والحجم، وعدد الـ parameters.
4. بترجّع `LoadedModel`.

الدوال الصغيرة:

| الدالة | شو بتعمل |
|---|---|
| `sentence_transformer(mteb_model)` | بتطلّع الموديل الحقيقي من جوا غلاف MTEB، إذا موجود |
| `size_info(st_model)` | بتجمع عدد الـ parameters وحجمها بالـ MB |
| `normalizes(st_model)` | بتشوف إذا آخر طبقة بالموديل هي `Normalize` |

---

## 8. `stores/tasks/`: من وين منجيب الامتحان

### `TaskInterface.py`

نفس الفكرة: كل provider لازم يكون عنده `create(name, entry, subsets, splits)`، وبيرجّع تاسك MTEB.

### `providers/MTEBTaskProvider.py`

```python
return mteb.get_task(name, hf_subsets=subsets, eval_splits=splits)
```

سطر واحد. MTEB بيعرف التاسك وبينزّل الداتا تبعها من Hugging Face، على نفس النسخة دايماً.

### `providers/LocalBEIRTaskProvider.py`

هون منحوّل الداتا الاصطناعية تبعنا (فولدر `data/`) لتاسك بيفهمه MTEB.

| الدالة | شو بتعمل |
|---|---|
| `read_beir(folder, split, keep_queries)` | بتقرأ `corpus.jsonl` (المقاطع) و`queries.jsonl` (الأسئلة) و`qrels/<split>.tsv` (مين المقطع الصح لكل سؤال). إذا `keep_queries` موجودة، بتاخد بس هالأسئلة |
| `reviewed_query_ids(review_csv)` | بتقرأ ملف المراجعة البشرية، وبترجّع الأسئلة اللي أخدت 1 بالمعايير الثلاثة |
| `folder_hash(folder)` | بصمة لمحتوى الفولدر. إذا تغيّر ملف، بتتغير البصمة، فـ MTEB بيعرف إنو لازم يعيد التقييم وما يستعمل نتيجة قديمة |
| `make_local_retrieval_task(...)` | بتبني تاسك MTEB "على الطاير" |

**كيف `make_local_retrieval_task` بتبني التاسك:**

1. **`TaskMetadata(...)`:** وصف التاسك: الاسم، ونوعها Retrieval، ولغتها `ara-Arab`، والعلامة
   الرئيسية `ndcg_at_10`، والـ revision (البصمة).
2. **`load_data(self)`:** الدالة اللي MTEB بيناديها ليجيب الداتا. لكل split بتقرأ الفولدر
   وبتعبّي `self.dataset` بالشكل اللي MTEB بيستناه: `corpus` و`queries` و`relevant_docs`.
3. **`type(name, (AbsTaskRetrieval,), {...})`:** هون منعمل class جديد وقت التشغيل. كأنك كاتب:

   ```python
   class SyntheticWikiArRetrieval(AbsTaskRetrieval):
       metadata = ...
       def load_data(self): ...
   ```

   بس بدل ما نكتبه بإيدنا لكل فولدر، منولّده من الـ config.

### `TaskProviderFactory.py`

**`create(entry)`:** إذا السطر فيه `local_beir:` ← `LocalBEIRTaskProvider`، وإلا ← `MTEBTaskProvider`.

**`build_tasks(tasks_cfg, suites, only)`** بتمشي على 4 خطوات:

1. **بتجمع التاسكات** من الأقسام المختارة، وإذا كاتب `--tasks` بتاخد بس هدول.
2. **بتحل مشكلة التاسك المكررة:** `MLQARetrieval` موجودة بقسم العربي (`ara-ara`) وبقسم
   الإنجليزي (`eng-eng`). بدل ما نشغّلها مرتين، منشغّلها **مرة وحدة** على الاتنين (`_union`)، وكل
   قسم بياخد لغته بس وقت قراءة النتائج.
3. **بتنشئ كائن التاسك** لكل اسم، مرة وحدة.
4. **بترجّع `TaskSpec`** لكل (قسم، تاسك).

**`unique_tasks(specs)`:** بتشيل التكرار من القائمة قبل ما نعطيها لـ MTEB. `id(spec.task)` هو رقم
الكائن بالذاكرة، فإذا نفس الكائن موجود مرتين منحطه مرة.

---

## 9. `controllers/`: خطوات الشغل

### `BaseController.py`: الأب

```python
class BaseController:
    def __init__(self, cfg):
        self.cfg = cfg                                        # الإعدادات
        self.output_dir = Path(cfg.get("output_dir", "results"))  # وين منحفظ
        self.log = logging.getLogger(f"arbench.{type(self).__name__}")  # الرسائل باسم الـ controller
```

`set_seed(seed)` بتثبّت العشوائية بـ Python وNumPy وPyTorch، لحتى إذا شغلت نفس الشي مرتين تطلع
نفس النتيجة.

كل الـ controllers بيورثوا منه (`class EvaluationController(BaseController)`)، فبيصير عندهم
`self.cfg` و`self.output_dir` و`self.log` بدون ما نكررهم.

### `EvaluationController.py`: قلب البنشمارك

**`__init__(cfg, load_model=None)`:** الـ `load_model` بتكون عادةً تبع الـ factory. بالتستات منعطيه
موديل وهمي بدالها، لحتى التستات تشتغل بدون إنترنت وبدون GPU.

**`run_benchmark(models, specs)`:**

1. بيحفظ `config_used.yaml`: شو كانت الإعدادات بهالتشغيلة بالزبط.
2. لكل موديل بينادي `run_model`، وإذا موديل وقع، بيسجّل الخطأ وبيكمل بالتاني (`try/except`).

**`run_model(spec, specs)`:** الخطوات بالترتيب:

| # | الكود | شو بيعمل |
|---|---|---|
| 0 | `resolve_device`, `set_seed` | بيختار الجهاز وبيثبّت العشوائية |
| 1 | `self.load_model(...)` | بيحمّل الموديل ← `LoadedModel` |
| 2 | `mteb.evaluate(...)` | **التقييم كله.** بيعطي MTEB الموديل والتاسكات والـ batch size ومكان الـ cache |
| 3 | `extract_scores(...)` | بياخد من نتيجة MTEB بس اللغات والأجزاء اللي طلبناها |
| 4 | `EfficiencyController(...).run(...)` | السرعة والذاكرة |
| 5 | `record = {...}` | بيجمع كل شي بقاموس واحد |
| 6 | `results.json` و`scores.csv` | الحفظ |

**شو يعني `cache` و`overwrite_strategy="only-missing"`؟**

- MTEB بيحفظ نتيجة كل تاسك خلصت بـ `results/mteb_cache`.
- إذا وقف التشغيل بالنص وأعدته، بيكمّل من وين وقف وما بيعيد اللي خلص.

**`extract_scores(model_result, specs)`:**

- لكل نتيجة من MTEB، ولكل split ولغة: إذا مش من اللي طلبناهم بيتجاهلها (`continue`).
- بياخد بس المقاييس اللي بـ `KEEP_METRICS`.
- إذا العلامة الرئيسية مش موجودة، بيسجّلها كخطأ.
- بالآخر بيفحص: في تاسك ما رجعلها ولا نتيجة؟ بيسجّلها كخطأ كمان، لحتى ما تضيع بصمت.

**`overlap_flags(info, specs)`:** بتعلّم على التاسكات اللي علامة الموديل فيها مش عادلة:

- إذا الموديل تدرّب على داتا التاسك (من معلومات MTEB، أو من `training_overlap` بـ
  `models.yaml`).
- أو إذا الموديل نفسه انستعمل ليبني التاسك (`selected_with`). هيك حالة e5-base مع داتانا
  الاصطناعية، لأنه هو اللي فلتر الأسئلة.

**`environment(device)`:** كل شي عن الجهاز والمكتبات: اسم الـ GPU، ونسخة CUDA وPython وtorch
وMTEB، ورقم الـ commit تبع الكود. هيك بعد سنة بتعرف كيف طلعت هالنتيجة بالزبط.

**`config_hash(cfg)`:** بصمة قصيرة للإعدادات. إذا نتيجتين إلهم نفس البصمة، فانشغلوا بنفس الإعدادات.

### `EfficiencyController.py`: السرعة والكلفة

**`run(model, batch_size)`:** بياخد عينة نصوص من الداتا الاصطناعية (`sample_texts`)، وبيقيس
(`measure`).

**`measure(encode, queries, documents, batch_size, warmup)`:**

1. **Warm-up:** بيشغّل الموديل كم مرة بالأول بدون ما يحسب. أول تشغيل دايماً أبطأ، لأنه في تحميل
   وتجهيز.
2. **الأسئلة واحد واحد:** متل البحث الحقيقي، وبيحسب الوقت لكل سؤال.
3. **المقاطع دفعات:** متل بناء الـ index، وبيحسب الوقت لكل دفعة.
4. بيرجّع:

| الحقل | شو هو |
|---|---|
| `query_latency_ms_p50` | الوقت "العادي" لسؤال واحد (نص الأسئلة أسرع منه) |
| `query_latency_ms_p95` | الوقت لما يكون بطيء (95% من الأسئلة أسرع منه) |
| `doc_batch_latency_ms_p50` / `p95` | نفس الشي لكل دفعة مقاطع |
| `throughput_docs_per_s` | كم مقطع بالثانية |
| `peak_gpu_memory_mb` | أعلى استهلاك ذاكرة GPU |
| `index_mb_per_1m_docs` | dimension × 4 bytes × مليون: قديش بياخد index لمليون مقطع |

**ليش `_sync()`؟** أوامر الـ GPU بترجع فوراً قبل ما يخلص الشغل فعلياً. `torch.cuda.synchronize()`
بتستنى الـ GPU يخلص، لحتى الوقت اللي منقيسه يكون حقيقي.

### `ReportController.py`: الجدول

**`write()`:** بيقرأ كل `results/*/results.json`، وبيبني الجدول، وبيكتب 3 ملفات:

- `leaderboard.md`: الجدول للقراءة.
- `summary.csv`: سطر لكل موديل.
- `scores_all.csv`: كل الأرقام.

**الحسابات:**

| الدالة | الحساب |
|---|---|
| `task_scores(record)` | علامة كل تاسك = معدل العلامة الرئيسية على لغاتها وأجزائها |
| `suite_scores(record)` | علامة كل قسم = معدل علامات تاسكاته |
| `final_score(record)` | Σ (وزن القسم × علامته) ÷ Σ الأوزان. إذا ناقصة تاسك بقسم إله وزن ← `None`، وبيبين بالجدول "incomplete" |
| `borda(records)` | بكل تاسك، كل موديل بياخد نقطة عن كل موديل غلبه. طريقة ترتيب ما بتتأثر بإنو المقاييس مختلفة |
| `competition_ranks(keys)` | ترتيب متل الرياضة: إذا تعادل اتنين بياخدوا 1 و1، والتالت بياخد 3 |
| `retrieval_detail(record, suite)` | معدل كل مقياس استرجاع (R@1، MRR@10...) على تاسكات القسم |

**`build(records)`:** بيبني الـ Markdown: الجدول الرئيسي، وجدول لكل تاسك، وجدول تفاصيل الاسترجاع،
وجدول السرعة، والأخطاء إذا في.

### `ValidationController.py`: المقارنة

- **`compare(records)`:** لكل سكور منشور (من `validation.yaml`)، بيلاقي السكور تبعنا لنفس الموديل
  والتاسك واللغة والجزء، وبيحسب الفرق. `ok = abs(diff) <= tolerance`، يعني الفرق أقل من نقطة.
- **`to_markdown(...)` و`write(...)`:** بيكتب `validation.md` كجدول، مع معلومات الجهاز.

---

## 10. `configs/`: ملفات الإعدادات

| الملف | شو فيه |
|---|---|
| `benchmark.yaml` | وين منحفظ، وأي أقسام منشغّل، وإعدادات التشغيل الثابتة (device، seed، batch_size، max_seq_length)، وإعدادات قياس السرعة |
| `tasks.yaml` | الأقسام: وزن كل قسم، وعلامته الرئيسية، وتاسكاته، ولكل تاسك لغاته وأجزاؤه |
| `models.yaml` | الموديلات: الاسم، والـ loader، والـ revision، والـ prompts، والـ batch size |
| `validation.yaml` | بياخد من `benchmark.yaml` (`extends`) وبيغيّر: الموديلات، والتاسكات، والسكورات المنشورة، والحد المسموح |

**مثال سطر موديل:**

```yaml
- name: bge-m3                     # الاسم القصير (--models bge-m3)
  model: BAAI/bge-m3               # اسمه على Hugging Face
  loader: sentence_transformers    # ← EmbeddingProviderFactory بيختار SentenceTransformersProvider
  prompts: {}                      # بدون بادئات
  batch_size: 16                   # أصغر، لأنه موديل كبير
```

---

## 11. `tests/`: كيف منتأكد إنو الكود صح

| الملف | شو بيفحص |
|---|---|
| `fakes.py` | موديل وهمي (`HashEncoder`): بيحوّل الكلمات لأرقام بالـ hash. النصوص اللي فيها نفس الكلمات بيطلعلها vectors قريبة. ما بيحتاج تنزيل ولا GPU |
| `test_metrics.py` | `helpers/metrics.py` بيطلّع نفس أرقام ranx وpytrec_eval، على داتا عشوائية |
| `test_pipeline.py` | **تشغيلة كاملة** بالموديل الوهمي على الداتا الاصطناعية: الملفات انكتبت، والـ JSON مطابق للـ schema، وكل تاسك وجزء إلها علامة، و**أرقام MTEB = أرقامنا المستقلة** |
| `test_report.py` | العلامة النهائية، والـ Borda، والتعادل، والـ incomplete، والـ validation، والتعليم على الموديل اللي بنى التاسك |
| `test_tasks.py` | قراءة الداتا الاصطناعية، والمراجعة البشرية، والبصمة، وتحميل التاسك المحلية، ومنع التكرار |

**لتشغيلهم:** `pytest -q`. لازم يطلع `27 passed`.

---

## 12. شو بيطلع بالآخر (results/)

```
results/
  leaderboard.md         ← الجدول للقراءة
  summary.csv            ← سطر لكل موديل
  scores_all.csv         ← كل رقم، لكل موديل وتاسك ولغة وجزء ومقياس
  config_used.yaml       ← إعدادات آخر تشغيلة
  e5-base/
    results.json         ← كل شي عن هالموديل (شكله بـ schemas/results.schema.json)
    scores.csv           ← نفس العلامات كجدول
  mteb_cache/            ← النتائج الخام تبع MTEB (لتكمّل إذا وقف)
```

**`results.json` من جوا:**

```json
{
  "schema_version": "1.0",
  "model": { "name": "e5-base", "revision": "d13f1b2...", "prompts": {...}, "max_seq_length": 512, ... },
  "run":   { "seed": 42, "batch_size": 32, "environment": { "gpu": "...", "mteb": "2.28.9", ... } },
  "not_zero_shot_on": ["SyntheticWikiArRetrieval (used to build it)"],
  "tasks": [ { "suite": "arabic_retrieval", "task": "...", "main_score": 0.61, "metrics": {...} }, ... ],
  "errors": [],
  "efficiency": { "query_latency_ms_p50": 8.1, "throughput_docs_per_s": 950.2, ... }
}
```

---

## 13. أسئلة بتتكرر

**بدي ضيف موديل؟**
سطر جديد بـ `configs/models.yaml`. ما بتلمس الكود.

**بدي ضيف نوع موديل جديد (Cohere مثلاً)؟**

1. ملف `stores/embedding/providers/CohereProvider.py` فيه class بيورث `EmbeddingInterface` وبيكتب
   `load_encoder`.
2. سطر بـ `models/enums/LoaderEnum.py`: `COHERE = "cohere"`.
3. سطرين بـ `EmbeddingProviderFactory.create`.

**بدي ضيف داتا جديدة؟**

- تاسك من MTEB: سطر بـ `configs/tasks.yaml`.
- داتا تبعنا: فولدر بـ `data/` بصيغة BEIR، وسطر بـ `tasks.yaml` فيه `local_beir:`.

**وين بتنحسب العلامة النهائية؟**
`ReportController.final_score`.

**وين بيتحدد الطول الأقصى للنص؟**
`run.max_seq_length` بـ `benchmark.yaml`، وبيتطبّق بـ `EmbeddingProviderFactory.apply_max_length`.

**ليش في `if loader == ...` بالـ factory بدل ما ننادي الـ provider مباشرة؟**
لحتى باقي الكود ما يعرف شي عن أنواع الموديلات. `EvaluationController` بس بيقول "حمّلّي هالموديل"،
وما بيهمه من وين إجا.
