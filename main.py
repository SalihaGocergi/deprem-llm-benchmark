import os
os.environ["HF_TOKEN"] = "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"
import pandas as pd
import re
import torch
import time
import os
import numpy as np
from sklearn.model_selection import train_test_split
from datasets import Dataset
from sklearn.utils.class_weight import compute_class_weight
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
from peft import LoraConfig, get_peft_model, TaskType
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

# 1) DOSYA OKUMA
df = pd.read_excel("tweets.xlsx", engine="openpyxl")

print(df.head(10))
print(df.columns)
print(df.shape)

# 2 — SOSYAL MEDYA METİN TEMİZLİĞİ
def clean_text(text):
    text = str(text)
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = text.replace("#", "")
    text = re.sub(r"[^\w\sçğıöşüÇĞİÖŞÜ]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

df["clean_tweet"] = df["tweet"].apply(clean_text)

# 3 — DUPLICATE + BOŞ VERİ TEMİZLİĞİ
df = df.dropna(subset=["clean_tweet"])
df = df[df["clean_tweet"].str.strip() != ""]
df = df.drop_duplicates(subset=["clean_tweet"])
print("Temizlik Sonrası Veri Boyutu:", df.shape)

# 4 - TRAIN / VAL / TEST SPLIT
train_df, temp_df = train_test_split(
    df, test_size=0.2, stratify=df["label_id"], random_state=42
)
val_df, test_df = train_test_split(
    temp_df, test_size=0.5, stratify=temp_df["label_id"], random_state=42
)

# İndeks senkronizasyon hatalarını önlemek için reset_index şarttır
train_df_clean = train_df.reset_index(drop=True)
val_df_clean = val_df.reset_index(drop=True)
test_df_clean = test_df.reset_index(drop=True)

print("Train:", train_df_clean.shape)
print("Validation:", val_df_clean.shape)
print("Test:", test_df_clean.shape)

# ==========================================
# 5 — HUGGINGFACE DATASET FORMATI
# ==========================================
train_dataset = Dataset.from_pandas(train_df_clean)
val_dataset = Dataset.from_pandas(val_df_clean)
test_dataset = Dataset.from_pandas(test_df_clean)

class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(train_df_clean["label_id"]),
    y=train_df_clean["label_id"].values
)
print("\nHesaplanan Sınıf Ağırlıkları:", class_weights)

# ==========================================
# 6 — DENEYSEL PROTOKOL VE MODEL TANIMLARI
# ==========================================
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🚀 Aktif Çalışma Donanımı: {device.upper()}")

MODELS_DICT = {
    "SmolLM2-360M": "HuggingFaceTB/SmolLM2-360M",
    # TinyLlama'nın sorun çıkaran ara adımı yerine en stabil ana versiyonunu koyduk:
    "TinyLlama-1.1B": "TinyLlama/TinyLlama-1.1B-intermediate-step-1195k-token-2.5T", 
    "Qwen2.5-1.5B": "Qwen/Qwen2.5-1.5B",
    "Gemma-2B": "google/gemma-2-2b"
}

benchmark_results = {}
hata_analizi_havuzu = [] 
SEEDS = [42, 101, 2023]
NUM_LABELS = 5

class CustomTrainer(Trainer):
    def __init__(self, class_weights, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # class_weights vektörünü ilk başta CPU/GPU cihazına taşıyoruz
        self.class_weights = torch.tensor(class_weights, dtype=torch.float32).to(self.args.device)
        
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.get("labels")
        outputs = model(**inputs)
        logits = outputs.get("logits")
        
        # Ağırlıkların veri tipini, modelin o anki veri tipiyle (Half/Float) eşitleme
        current_weight = self.class_weights.to(model.dtype)
        
        loss_fct = torch.nn.CrossEntropyLoss(weight=current_weight)
        loss = loss_fct(logits.view(-1, self.model.config.num_labels), labels.view(-1))
        return (loss, outputs) if return_outputs else loss

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    precision, recall, f1_macro, _ = precision_recall_fscore_support(labels, preds, average="macro", zero_division=0)
    _, _, f1_weighted, _ = precision_recall_fscore_support(labels, preds, average="weighted", zero_division=0)
    acc = accuracy_score(labels, preds)
    return {"accuracy": acc, "macro_f1": f1_macro, "weighted_f1": f1_weighted}

# ==========================================
# 7 — DÖNGÜSEL MODEL EĞİTİM VE DEĞERLENDİRME
# ==========================================
for model_key, model_path in MODELS_DICT.items():
    print(f"\n==================== BAŞLIYOR: {model_key} ====================")
    benchmark_results[model_key] = {}
    
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, padding_side="right")
    
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.add_special_tokens({'pad_token': '[PAD]'})
        
    def preprocess_function(examples):
        return tokenizer(examples["clean_tweet"], truncation=True, padding="max_length", max_length=128)
    
    tokenized_train = train_dataset.map(preprocess_function, batched=True)
    tokenized_val = val_dataset.map(preprocess_function, batched=True)
    tokenized_test = test_dataset.map(preprocess_function, batched=True)
    
    tokenized_train = tokenized_train.rename_column("label_id", "labels")
    tokenized_val = tokenized_val.rename_column("label_id", "labels")
    tokenized_test = tokenized_test.rename_column("label_id", "labels")
    
    # Verileri saf Python listesi/sözlüğü olarak bırakıyoruz ki torchvision kontrolü tetiklenmesin.
    tokenized_train.reset_format()
    tokenized_val.reset_format()
    tokenized_test.reset_format()

    # --------------------------------------------------------------------------
    # 7.1. BASELINE DEĞERLENDİRME (Zero-Shot)
    # --------------------------------------------------------------------------
    print(f"[{model_key}] Fine-Tuning Öncesi Baseline Testi Çalıştırılıyor...")
    
    baseline_model = AutoModelForSequenceClassification.from_pretrained(
        model_path, num_labels=NUM_LABELS, trust_remote_code=True
    )
    baseline_model.resize_token_embeddings(len(tokenizer))
    baseline_model.config.pad_token_id = tokenizer.pad_token_id
    baseline_model.to(device)
    baseline_model.eval()
    
    baseline_preds = []
    baseline_labels = []
    
    raw_input_ids = tokenized_test["input_ids"]
    raw_attention_mask = tokenized_test["attention_mask"]
    raw_labels = tokenized_test["labels"]
    
    with torch.no_grad():
        for i in range(0, len(raw_labels), 8):
            batch_input = torch.tensor(raw_input_ids[i:i+8]).to(device)
            batch_mask = torch.tensor(raw_attention_mask[i:i+8]).to(device)
            
            outputs = baseline_model(input_ids=batch_input, attention_mask=batch_mask)
            preds = torch.argmax(outputs.logits, dim=-1).cpu().numpy()
            
            baseline_preds.extend(preds)
            baseline_labels.extend(raw_labels[i:i+8])
            
    p, r, f1_m, _ = precision_recall_fscore_support(baseline_labels, baseline_preds, average="macro", zero_division=0)
    _, _, f1_w, _ = precision_recall_fscore_support(baseline_labels, baseline_preds, average="weighted", zero_division=0)
    
    benchmark_results[model_key]["Baseline_Macro_F1"] = f1_m
    benchmark_results[model_key]["Baseline_Weighted_F1"] = f1_w
    
    del baseline_model
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    
    # --------------------------------------------------------------------------
    # 7.2. FINE-TUNING SÜRECİ (LoRA & Multi-Seed)
    # --------------------------------------------------------------------------
    seed_runs = []
    gpu_memory_used = 0
    model_size_mb = 0
    avg_inference_ms = 0
    
    for seed in SEEDS:
        print(f"--> {model_key} - Eğitim Başlatılıyor | Seed: {seed}")
        torch.manual_seed(seed)
        np.random.seed(seed)
        
        base_model = AutoModelForSequenceClassification.from_pretrained(
            model_path, num_labels=NUM_LABELS, trust_remote_code=True, torch_dtype=torch.float16
        )
        base_model.resize_token_embeddings(len(tokenizer))
        base_model.config.pad_token_id = tokenizer.pad_token_id
        
        model_size_mb = sum(p.numel() * p.element_size() for p in base_model.parameters()) / (1024 ** 2)
        
        lora_config = LoraConfig(
            r=8,
            lora_alpha=16,
            target_modules=["q_proj", "v_proj", "k_proj", "o_proj"], 
            lora_dropout=0.1,
            bias="none",
            task_type=TaskType.SEQ_CLS
        )
        
        lora_model = get_peft_model(base_model, lora_config)
        lora_model.to(device)
        
        training_args = TrainingArguments(
            output_dir=f"./results_{model_key}_seed_{seed}",
            num_train_epochs=3,                     
            per_device_train_batch_size=4, 
            per_device_eval_batch_size=8,
            learning_rate=2e-4,                    
            eval_strategy="epoch",
            save_strategy="epoch",
            logging_steps=10,
            seed=seed,
            report_to="none",
            use_cpu=(device == "cpu")
        )
        
        trainer = CustomTrainer(
            class_weights=class_weights,
            model=lora_model,
            args=training_args,
            train_dataset=tokenized_train,
            eval_dataset=tokenized_val,
            compute_metrics=compute_metrics
        )
        
        start_train_time = time.time()
        trainer.train()
        end_train_time = time.time()
        
        training_duration = end_train_time - start_train_time
        if torch.cuda.is_available():
            gpu_memory_used = torch.cuda.max_memory_allocated() / (1024 ** 3)
        
        # Test seti değerlendirmesi - torchvision hatasını ezmek için liste tabanlı çıkarım
        lora_model.eval()
        test_preds = []
        test_labels = []
        inf_times = []
        
        for idx in range(len(raw_labels)):
            inp = torch.tensor([raw_input_ids[idx]]).to(device)
            msk = torch.tensor([raw_attention_mask[idx]]).to(device)
            
            t0 = time.time()
            with torch.no_grad():
                outputs = lora_model(input_ids=inp, attention_mask=msk)
            t1 = time.time()
            
            inf_times.append((t1 - t0) * 1000) 
            pred = torch.argmax(outputs.logits, dim=-1).cpu().item()
            
            test_preds.append(pred)
            test_labels.append(int(raw_labels[idx]))
            
        p_m, r_m, f1_m, _ = precision_recall_fscore_support(test_labels, test_preds, average="macro", zero_division=0)
        _, _, f1_w, _ = precision_recall_fscore_support(test_labels, test_preds, average="weighted", zero_division=0)
        acc = accuracy_score(test_labels, test_preds)
        
        seed_runs.append({
            "accuracy": acc,
            "macro_f1": f1_m,
            "weighted_f1": f1_w,
            "train_time": training_duration
        })
        
        avg_inference_ms = np.mean(inf_times)
        
        if len(hata_analizi_havuzu) < 5:
            for idx in range(len(test_labels)):
                if test_preds[idx] != test_labels[idx] and len(hata_analizi_havuzu) < 5:
                    hata_analizi_havuzu.append({
                        "Model": model_key,
                        "Tweet": test_df_clean.iloc[idx]["clean_tweet"],
                        "Gerçek Sınıf": test_labels[idx],
                        "Tahmin Edilen": test_preds[idx]
                    })

        del lora_model, base_model, trainer
        if torch.cuda.is_available(): torch.cuda.empty_cache()
        
    acc_list = [run["accuracy"] for run in seed_runs]
    macro_list = [run["macro_f1"] for run in seed_runs]
    weighted_list = [run["weighted_f1"] for run in seed_runs]
    time_list = [run["train_time"] for run in seed_runs]
    
    benchmark_results[model_key]["Final_Metrics"] = {
        "Accuracy": f"{np.mean(acc_list):.4f} ± {np.std(acc_list):.4f}",
        "Macro_F1": f"{np.mean(macro_list):.4f} ± {np.std(macro_list):.4f}",
        "Weighted_F1": f"{np.mean(weighted_list):.4f} ± {np.std(weighted_list):.4f}",
        "Eğitim Süresi": f"{np.mean(time_list):.1f}s",
        "Inference": f"{avg_inference_ms:.2f} ms",
        "Model Boyutu": f"{model_size_mb:.1f} MB",
        "GPU Bellek": f"{gpu_memory_used:.2f} GB"
    }

# ==========================================
# 8 — RAPORLAMA VE STANDART TABLOLAR
# ==========================================
print("\n\n" + "="*50)
print("     RAPOR İÇİN GEREKLİ ÇIKTILAR")
print("="*50)

print("\n b) STANDART SONUÇ TABLOSU:")
print("-" * 120)
print(f"{'Model':<15} | {'Parametre':<10} | {'FT Yöntemi':<10} | {'Macro-F1 (Metrik-1)':<20} | {'Weighted-F1 (Metrik-2)':<23} | {'Eğitim Süresi':<13} | {'Inference':<15} | {'Model Boyutu'}")
print("-" * 120)
for model_name, data in benchmark_results.items():
    metrics = data["Final_Metrics"]
    print(f"{model_name:<15} | {'LoRA-r8':<10} | {'Fine-tuned':<10} | {metrics['Macro_F1']:<20} | {metrics['Weighted_F1']:<23} | {metrics['Eğitim Süresi']:<13} | {metrics['Inference']:<15} | {metrics['Model Boyutu']}")
print("-" * 120)

print("\n c) ZERO-SHOT BASELINE KARŞILAŞTIRMASI:")
for model_name, data in benchmark_results.items():
    print(f"- {model_name} -> Baseline Macro-F1: {data['Baseline_Macro_F1']:.4f} | Baseline Weighted-F1: {data['Baseline_Weighted_F1']:.4f}")

print("\n d) HATA ANALİZİ İÇİN BAŞARISIZ ÖRNEKLER (En az 5 Adet):")
for idx, hata in enumerate(hata_analizi_havuzu):
    print(f"\nHata {idx+1} [Model: {hata['Model']}]")
    print(f"Metin: {hata['Tweet']}")
    print(f"Gerçek Sınıf ID: {hata['Gerçek Sınıf']} | Modelin Yanlış Tahmini: {hata['Tahmin Edilen']}")
