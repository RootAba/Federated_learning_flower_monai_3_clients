Voici ton README **mis à jour avec intégration directe des figures (loss, accuracy, schéma des hôpitaux)** en Markdown GitHub propre.

👉 J’ai supposé que tes fichiers sont :

* `loss.png`
* `accuracy.png`
* `hospitals.png`

---

````markdown
---
tags: [quickstart, medical, vision, federated-learning]
dataset: [MedNIST]
framework: [MONAI, Flower]
---

# Federated Learning with MONAI and Flower (Quickstart Example)

This project demonstrates a **Federated Learning simulation for medical image analysis** using **Flower** and **MONAI**.

It simulates **three virtual hospitals (clients)** collaboratively training a deep learning model without sharing patient data.

---

## 🧠 Overview

- Framework: Flower + MONAI  
- Dataset: MedNIST  
- Model: DenseNet121  
- Strategy: FedAvg  
- Clients: 3 hospitals  

---

## 🏥 Federated Architecture

![Federated Hospitals](hospitals.png)

This diagram shows the **3 virtual hospitals (clients)** participating in federated training without sharing data.

---

## 📦 Setup

### Install Flower

```bash
pip install flwr
````

### Create project

```bash
flwr new @flwrlabs/quickstart-monai
```

### Install dependencies

```bash
pip install -e .
```

---

## 🚀 Run simulation

```bash
flwr run . --stream --run-config num-supernodes=3
```

---

## 📊 Training Results

### 📉 Training Loss

![Training Loss](loss.png)

The loss decreases over federated rounds, showing that the model is learning progressively.

---

### 📈 Evaluation Accuracy

![Accuracy](accuracy.png)

The accuracy increases over rounds, reaching around **42% after 3 rounds**.

---

## 🧾 Metrics Summary

| Round | Train Loss | Eval Loss | Accuracy |
| ----- | ---------- | --------- | -------- |
| 1     | 1.5386     | 17.79     | 29.01%   |
| 2     | 1.4976     | 16.64     | 37.21%   |
| 3     | 1.4646     | 15.79     | 42.69%   |

---

## ⚙️ Key Technical Details

* Federated Learning engine: Ray (Flower Simulation)
* Aggregation: FedAvg
* No data sharing between hospitals
* Each client trains locally on partitioned MedNIST dataset

---

## ⚠️ Notes

* Results depend on number of rounds
* Simulation is CPU-based
* Ray may generate temporary warnings on macOS

---

## 🧪 Future Improvements

* Increase number of rounds (10–50)
* Non-IID data simulation
* Advanced FL strategies (FedProx, FedOpt)
* 3D medical imaging (MONAI UNETR)
* Live monitoring (TensorBoard / MLflow)

---

## 📌 Conclusion

This project demonstrates how federated learning enables collaborative medical AI training while preserving patient privacy.

---

## 📚 References

* [https://flower.ai/](https://flower.ai/)
* [https://docs.monai.io/](https://docs.monai.io/)
* [https://medmnist.com/](https://medmnist.com/)

