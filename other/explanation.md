I'll help you understand the files and guide you on how to start with specific models for LLM/SLM training using RAG. Let me first check the current project structure and then explain everything in Arabic.

## 📋 شرح جميع الملفات في مشروعك

### ✅ الملفات الموجودة والضرورية:

**🎓 ملفات التدريب الرئيسية:**

- **[custom-llm-finetuning.ipynb](cci:7://file:///j:/Fine-tune-llms-projects/llama-huggingface/claude/custom-llm-finetuning.ipynb:0:0-0:0)** - دفتر الملاحظات الرئيسي للتدريب
- **[data_preparation.py](cci:7://file:///j:/Fine-tune-llms-projects/llama-huggingface/claude/data_preparation.py:0:0-0:0)** - أدوات متقدمة لتحضير البيانات
- **[model_selector.py](cci:7://file:///j:/Fine-tune-llms-projects/llama-huggingface/claude/model_selector.py:0:0-0:0)** - اختيار ذكي للنماذج
- **[evaluation.py](cci:7://file:///j:/Fine-tune-llms-projects/llama-huggingface/claude/evaluation.py:0:0-0:0)** - تقييم أداء النموذج
- **[model_export.py](cci:7://file:///j:/Fine-tune-llms-projects/llama-huggingface/claude/model_export.py:0:0-0:0)** - تصدير ونشر النماذج

**🔧 ملفات RAG:**

- **[advanced-rag-langchain-faiss.py](cci:7://file:///j:/Fine-tune-llms-projects/llama-huggingface/claude/advanced-rag-langchain-faiss.py:0:0-0:0)** - نظام RAG متقدم
- **[basic-rag-system-with-chromadb.py](cci:7://file:///j:/Fine-tune-llms-projects/llama-huggingface/claude/basic-rag-system-with-chromadb.py:0:0-0:0)** - RAG بسيط
- **[pdf-rag-system.py](cci:7://file:///j:/Fine-tune-llms-projects/llama-huggingface/claude/pdf-rag-system.py:0:0-0:0)** - RAG مخصص لملفات PDF

**🤖 ملفات الاستدلال:**

- **[basic-llm-setup-hugging-face.py](cci:7://file:///j:/Fine-tune-llms-projects/llama-huggingface/claude/basic-llm-setup-hugging-face.py:0:0-0:0)** - إعداد بسيط للنماذج
- **[quantized-llm-for-low-memory.py](cci:7://file:///j:/Fine-tune-llms-projects/llama-huggingface/claude/quantized-llm-for-low-memory.py:0:0-0:0)** - استدلال بكفاءة ذاكرة

### 🗂️ الملفات غير المهمة (يمكن حذفها):

- **[fine-tune.md](cci:7://file:///j:/Fine-tune-llms-projects/llama-huggingface/claude/fine-tune.md:0:0-0:0)** - قديم، استبدل بالـ README.md الجديد
- **[ignore/](cci:9://file:///j:/Fine-tune-llms-projects/llama-huggingface/ignore:0:0-0:0)** - مجلد فارغ
- **[.agent/](cci:9://file:///j:/Fine-tune-llms-projects/llama-huggingface/.agent:0:0-0:0)** - غير ضروري

---

## 🚀 كيف تبدأ بتدريب نماذج محددة باستخدام RAG

### 💡 الفرق بين ملفات بايثون ودفاتر الملاحظات:

| **دفاتر الملاحظات (.ipynb)** | **ملفات بايثون (.py)** |
| ---------------------------- | ---------------------- |
| تفاعلية، خطوة بخطوة          | أوامر سريعة، أتمتة     |
| مناسبة للتعلم والتجربة       | مناسبة للإنتاج         |
| يمكن رؤية النتائج فوراً      | أسرع في التنفيذ        |
| مثالية للمبتدئين             | مثالية للمطورين        |

### 🎯 للتدريب - استخدم دفاتر الملاحظات:

**1. افتح [custom-llm-finetuning.ipynb](cci:7://file:///j:/Fine-tune-llms-projects/llama-huggingface/claude/custom-llm-finetuning.ipynb:0:0-0:0)**

```python
# اختر النموذج المناسب لك
CONFIG = {
    "model_name": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",  # للتدريب السريع
    # أو
    "model_name": "microsoft/phi-2",  # للبرمجة
    # أو
    "model_name": "google/gemma-2b-it",  # للاستخدام العام
}
```

### 🔍 لـ RAG - استخدم ملفات بايثون:

**1. RAG بسيط:**

```python
from basic_rag_system_with_chromadb import BasicRAG

rag = BasicRAG()
rag.load_documents("your_documents.txt")
answer = rag.query("سؤالك هنا")
```

**2. RAG متقدم:**

```python
from advanced_rag_langchain_faiss import AdvancedRAG

rag = AdvancedRAG()
rag.load_documents(["doc1.pdf", "doc2.txt"])
answer = rag.query("سؤالك هنا")
```

---

## 🎓 خطوات البدء الفعلية:

### الخطوة 1: اختر النموذج

```python
from model_selector import ModelSelector
selector = ModelSelector()
selector.print_model_recommendations()  # يعرض النماذج المناسبة لجهازك
```

### الخطوة 2: جهز البيانات (للتدريب)

```python
from data_preparation import DataPreparator
preparator = DataPreparator()
preparator.csv_to_alpaca("data.csv", "train.json", "سؤال", "سياق", "إجابة")
```

### الخطوة 3: ابدأ التدريب

1. افتح [custom-llm-finetuning.ipynb](cci:7://file:///j:/Fine-tune-llms-projects/llama-huggingface/claude/custom-llm-finetuning.ipynb:0:0-0:0)
2. عدل مسار البيانات
3. شغّل الخلايا واحدة تلو الأخرى

### الخطوة 4: جرب RAG

```python
# للتجربة السريعة
python advanced-rag-langchain-faiss.py
```

---

## 🎯 توصياتي لك:

**للمبتدئين:** ابدأ بـ [custom-llm-finetuning.ipynb](cci:7://file:///j:/Fine-tune-llms-projects/llama-huggingface/claude/custom-llm-finetuning.ipynb:0:0-0:0)
**للتجربة السريعة:** استخدم ملفات بايثون RAG
**للإنتاج:** استخدم [model_export.py](cci:7://file:///j:/Fine-tune-llms-projects/llama-huggingface/claude/model_export.py:0:0-0:0) لنشر النموذج

جميع الملفات مرتبطة وتعمل معاً - يمكنك تدريب نموذج ثم استخدام RAG معه!
