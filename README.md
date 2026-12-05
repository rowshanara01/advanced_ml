# Advanced ML Project (PyTorch + Transformers + FastAPI + Docker)

pip install -r requirements.txt

1. python train_cnn.py                 # ছবি: CNN (Fashion-MNIST) -> outputs/cnn/model.pt
   python train_cnn.py --data-dir my_images --arch resnet18 --pretrained   # নিজের ছবি, transfer learning
2. python finetune_text.py             # লেখা: DistilBERT fine-tune -> outputs/text
   python finetune_text.py --csv data.csv --model csebuetnlp/banglabert    # বাংলা
3. uvicorn serve:app --port 8000       # দুটো মডেল API হিসেবে, docs: /docs
4. docker build -t adv-ml . && docker run -p 8000:8000 adv-ml
