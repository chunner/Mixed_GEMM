import accel_ip
import torch
import time
import os
from torch.profiler import profile, ProfilerActivity

# ================== Model Load Mode Switch ==================
# Options: "offline" / "online"
MODEL_LOAD_MODE = "online"

# Online mirror (used only in online mode)
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
if MODEL_LOAD_MODE == "offline":
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['HF_HUB_OFFLINE'] = '1'
else:
    os.environ.pop('TRANSFORMERS_OFFLINE', None)
    os.environ.pop('HF_HUB_OFFLINE', None)

from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
from tool import replace_bert_layers, display_model_confidence, compute_activation_scale, register_qkv_profiling_hooks
import argparse

parser = argparse.ArgumentParser(description='Quantize DistilBERT model')
parser.add_argument('--pci', type=str, help='PCI address of the device')
args = parser.parse_args()
pci_addr = args.pci

# pci_addr = "0000:d8:00.0"





accel_ptr = accel_ip.xmmult_mixed_device_init(pci_addr)

# 1. Load and Quantize the Model
# ---- Offline loading (local path/cache only) ----
offline_model_name = "/home/aihuachun/models/distilbert_sst2"

# ---- Online loading (download from hub) ----
online_model_name = "distilbert-base-uncased-finetuned-sst-2-english"  # distilBERT fine-tuned on SST-2

if MODEL_LOAD_MODE == "offline":
    print(f"[Model Load] Offline mode, model = {offline_model_name}")
    tokenizer = DistilBertTokenizer.from_pretrained(offline_model_name, local_files_only=True)
    model = DistilBertForSequenceClassification.from_pretrained(offline_model_name, local_files_only=True)
elif MODEL_LOAD_MODE == "online":
    print(f"[Model Load] Online mode, model = {online_model_name}")
    tokenizer = DistilBertTokenizer.from_pretrained(online_model_name, local_files_only=False)
    model = DistilBertForSequenceClassification.from_pretrained(online_model_name, local_files_only=False)
else:
    raise ValueError(f"Unsupported MODEL_LOAD_MODE: {MODEL_LOAD_MODE}")

model.eval()

# 2. Gather a Calibration Set of Activations to Compute a Global Activation Scale
calib_sentences = [
    "The moonlight shimmered over the ocean as waves gently kissed the sandy shore, while distant lanterns flickered in the cool evening breeze. A lone traveler wandered along the coastline, footsteps sinking softly into the damp sand, lost in thought. The rhythmic sound of the water mixed with the rustling palms, creating a nice"
]
calib_activations = []
for sentence in calib_sentences:
    inputs = tokenizer(sentence, return_tensors="pt")   # shape: (1, L)
    with torch.no_grad():
        # Get the embedding output; shape: (B, L, 768). Here B=1.
        emb = model.distilbert.embeddings(inputs.input_ids)  # shape: (1, L, 768)
        # Remove the batch dimension.
        emb = emb.squeeze(0)  # shape: (L, 768)
        calib_activations.append(emb.cpu().numpy())

# Compute the activation scale using the robust method (percentile-based):
# global_act_scale_robust = compute_activation_scale(calib_activations, percentile=99.9, use_demo=0)
# print("Global Activation Scale (Robust):", global_act_scale_robust)

# # Compute the activation scale using the demo method (max-based):
global_act_scale_demo = compute_activation_scale(calib_activations, use_demo=1)
print("Global Activation Scale (Demo):", global_act_scale_demo)

test_sentence = calib_sentences[0]
print(f"input = '{test_sentence}'")


# ===================================CPU-only Inference
inputs = tokenizer(test_sentence, return_tensors="pt")
register_qkv_profiling_hooks(model) 

start_time = time.time()
with profile(
    activities=[ProfilerActivity.CPU],
    record_shapes=True,
    with_stack=True
)as prof:
    with torch.no_grad():
        outputs_cpu = model(inputs.input_ids)
        logits_cpu = outputs_cpu.logits
cpu_time = time.time() - start_time

print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=10))

print(f"CPU Inference Time: {cpu_time:.6f} seconds")
print("CPU Logits:", logits_cpu)


# ===================================Mixed-Precision FPGA Inference
#define MODE_FP16 0
#define MODE_INT8 1
#define MODE_INT4 2
#define MODE_INT32 3
config_map = {
    # Apply INT4 to all layers
    # "transformer.layer.0.attention.q_lin": 2, 
    # "transformer.layer.0.attention.k_lin": 2, 
    # "transformer.layer.0.attention.v_lin": 2, 
    # "transformer.layer.0.attention.out_lin": 2,      
    # "transformer.layer.0.ffn.lin1": 2,        
    # "transformer.layer.0.ffn.lin2": 2,        

    # "transformer.layer.1.attention.q_lin": 2, 
    # "transformer.layer.1.attention.k_lin": 2, 
    # "transformer.layer.1.attention.v_lin": 2, 
    # "transformer.layer.1.attention.out_lin": 2,      
    # "transformer.layer.1.ffn.lin1": 2,        
    # "transformer.layer.1.ffn.lin2": 2,        

    # "transformer.layer.2.attention.q_lin": 2, 
    # "transformer.layer.2.attention.k_lin": 2, 
    # "transformer.layer.2.attention.v_lin": 2, 
    # "transformer.layer.2.attention.out_lin": 2,      
    # "transformer.layer.2.ffn.lin1": 2,        
    # "transformer.layer.2.ffn.lin2": 2,        

    # "transformer.layer.3.attention.q_lin": 2, 
    # "transformer.layer.3.attention.k_lin": 2, 
    # "transformer.layer.3.attention.v_lin": 2, 
    # "transformer.layer.3.attention.out_lin": 2,      
    # "transformer.layer.3.ffn.lin1": 2,        
    # "transformer.layer.3.ffn.lin2": 2,        

    # "transformer.layer.4.attention.q_lin": 2, 
    # "transformer.layer.4.attention.k_lin": 2, 
    # "transformer.layer.4.attention.v_lin": 2, 
    # "transformer.layer.4.attention.out_lin": 2,      
    # "transformer.layer.4.ffn.lin1": 2,        
    # "transformer.layer.4.ffn.lin2": 2,        

    # "transformer.layer.5.attention.q_lin": 2, 
    # "transformer.layer.5.attention.k_lin": 2, 
    # "transformer.layer.5.attention.v_lin": 2, 
    # "transformer.layer.5.attention.out_lin": 2,      
    # "transformer.layer.5.ffn.lin1": 2,        
    # "transformer.layer.5.ffn.lin2": 2,     
    # Apply INT8 to all layers
    # "transformer.layer.0.attention.q_lin": 1, 
    # "transformer.layer.0.attention.k_lin": 1, 
    # "transformer.layer.0.attention.v_lin": 1, 
    # "transformer.layer.0.attention.out_lin": 1,      
    # "transformer.layer.0.ffn.lin1": 1,        
    # "transformer.layer.0.ffn.lin2": 1,        

    # "transformer.layer.1.attention.q_lin": 1, 
    # "transformer.layer.1.attention.k_lin": 1, 
    # "transformer.layer.1.attention.v_lin": 1, 
    # "transformer.layer.1.attention.out_lin": 1,      
    # "transformer.layer.1.ffn.lin1": 1,        
    # "transformer.layer.1.ffn.lin2": 1,        

    # "transformer.layer.2.attention.q_lin": 1, 
    # "transformer.layer.2.attention.k_lin": 1, 
    # "transformer.layer.2.attention.v_lin": 1, 
    # "transformer.layer.2.attention.out_lin": 1,      
    # "transformer.layer.2.ffn.lin1": 1,        
    # "transformer.layer.2.ffn.lin2": 1,        

    # "transformer.layer.3.attention.q_lin": 1, 
    # "transformer.layer.3.attention.k_lin": 1, 
    # "transformer.layer.3.attention.v_lin": 1, 
    # "transformer.layer.3.attention.out_lin": 1,      
    # "transformer.layer.3.ffn.lin1": 1,        
    # "transformer.layer.3.ffn.lin2": 1,        

    # "transformer.layer.4.attention.q_lin": 1, 
    # "transformer.layer.4.attention.k_lin": 1, 
    # "transformer.layer.4.attention.v_lin": 1, 
    # "transformer.layer.4.attention.out_lin": 1,      
    # "transformer.layer.4.ffn.lin1": 1,        
    # "transformer.layer.4.ffn.lin2": 1,        

    # "transformer.layer.5.attention.q_lin": 1, 
    # "transformer.layer.5.attention.k_lin": 1, 
    # "transformer.layer.5.attention.v_lin": 1, 
    # "transformer.layer.5.attention.out_lin": 1,      
    # "transformer.layer.5.ffn.lin1": 1,        
    # "transformer.layer.5.ffn.lin2": 1,        
    # Apply FP16 to all layers
    "transformer.layer.0.attention.q_lin": 0, 
    "transformer.layer.0.attention.k_lin": 0, 
    "transformer.layer.0.attention.v_lin": 0, 
    "transformer.layer.0.attention.out_lin": 0,      
    "transformer.layer.0.ffn.lin1": 0,        
    "transformer.layer.0.ffn.lin2": 0,        

    "transformer.layer.1.attention.q_lin": 0, 
    "transformer.layer.1.attention.k_lin": 0, 
    "transformer.layer.1.attention.v_lin": 0, 
    "transformer.layer.1.attention.out_lin": 0,      
    "transformer.layer.1.ffn.lin1": 0,        
    "transformer.layer.1.ffn.lin2": 0,        

    "transformer.layer.2.attention.q_lin": 0, 
    "transformer.layer.2.attention.k_lin": 0, 
    "transformer.layer.2.attention.v_lin": 0, 
    "transformer.layer.2.attention.out_lin": 0,      
    "transformer.layer.2.ffn.lin1": 0,        
    "transformer.layer.2.ffn.lin2": 0,        

    "transformer.layer.3.attention.q_lin": 0, 
    "transformer.layer.3.attention.k_lin": 0, 
    "transformer.layer.3.attention.v_lin": 0, 
    "transformer.layer.3.attention.out_lin": 0,      
    "transformer.layer.3.ffn.lin1": 0,        
    "transformer.layer.3.ffn.lin2": 0,        

    "transformer.layer.4.attention.q_lin": 0, 
    "transformer.layer.4.attention.k_lin": 0, 
    "transformer.layer.4.attention.v_lin": 0, 
    "transformer.layer.4.attention.out_lin": 0,      
    "transformer.layer.4.ffn.lin1": 0,        
    "transformer.layer.4.ffn.lin2": 0,        

    "transformer.layer.5.attention.q_lin": 0, 
    "transformer.layer.5.attention.k_lin": 0, 
    "transformer.layer.5.attention.v_lin": 0, 
    "transformer.layer.5.attention.out_lin": 0,      
    "transformer.layer.5.ffn.lin1": 0,        
    "transformer.layer.5.ffn.lin2": 0,     
}

replace_bert_layers(model, config_map, accel_ptr, path='')

start_time = time.time()
print("\nStarting Profiling...")
with profile(
    activities=[ProfilerActivity.CPU],
    record_shapes=True,
    with_stack=True
) as prof:
    with torch.no_grad():
        outputs_mixed = model(inputs.input_ids)
        logits_mixed = outputs_mixed.logits
fpga_time = time.time() - start_time
print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=10))

print(f"Mixed-Precision FPGA Inference Time: {fpga_time:.6f} seconds")
print("Mixed-Precision FPGA Logits:", logits_mixed)

# =================================== Compare Results
display_model_confidence(logits_cpu, "Full-Precision CPU")
display_model_confidence(logits_mixed, "Mixed-Precision FPGA")




