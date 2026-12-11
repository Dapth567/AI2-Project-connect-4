<div align="center">

# 🎮🐝 From Minimax to Swarm-Tuned Connect Four

**AI Project — Game Playing · Heuristic Search · Swarm Intelligence · Neuro-Symbolic AI**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dapth567/AI2-Project-connect-4/blob/main/AI_Project_Connect_Four_PSO.ipynb)
![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)

</div>

---

## 📌 แนวคิดของโปรเจกต์

ต่อยอดโค้ด **Tic-Tac-Toe** และ **Connect Four** ที่ใช้ Minimax แล้วตอบคำถามว่า
*"heuristic ที่ดีควรมีน้ำหนักเท่าไหร่?"* โดยให้ **Particle Swarm Optimization (PSO)** หาคำตอบแทนมนุษย์
เทียบกับ **Hill Climbing** และทดลองต่อด้วย **Neuro-Symbolic AI** — ให้ neural network เป็น "สัญชาตญาณ" ส่วน Alpha-Beta search เป็น "ตรรกะ"

```mermaid
flowchart LR
    A[Tic-Tac-Toe<br/>Minimax] --> B[Alpha-Beta<br/>+ Memoization]
    B --> C[Connect Four<br/>Weighted Heuristic]
    C --> D{จูนน้ำหนัก}
    D --> E[🐝 PSO]
    D --> F[⛰️ Hill Climbing]
    E --> G[🧠 Neuro-Symbolic<br/>NN + Alpha-Beta]
    G --> H[🎮 เล่นกับบอท]
```

## 🗂️ เนื้อหาใน Notebook

| # | ส่วน | หัวข้อในวิชา |
|:-:|---|---|
| 1 | **Tic-Tac-Toe:** Minimax → Alpha-Beta → Memoization (เทียบจำนวน node) และแก้ปัญหา "AI ชนะช้า" | Game Playing, Search |
| 2 | **Connect Four:** วิเคราะห์ว่าทำไม heuristic เดิมแพ้ + ออกแบบ heuristic แบบ weighted features | Game Playing, Heuristic |
| 3 | **PSO vs Hill Climbing:** หาน้ำหนัก heuristic ด้วยงบ fitness evaluation เท่ากัน | Swarm Intelligence, Iterative Improvement |
| 4 | **Neuro-Symbolic:** MLP เรียนจาก self-play 600 เกม แล้วใช้แทน heuristic ใน Alpha-Beta | Neuro-Symbolic AI |
| 5 | **เล่นกับบอท!** ท้าบอท PSO ที่ค้นลึก 4 ชั้น | — |

## 🧩 Heuristic ของ Connect Four

ดูทั้ง **69 หน้าต่าง** (ทุกแถว 4 ช่องในแนวนอน ตั้ง และทแยง) แล้วนับ features:

| Feature | ความหมาย |
|---|---|
| `my2` | หน้าต่างที่มีหมากเรา 2 ตัว + ว่าง 2 ช่อง |
| `my3` | หน้าต่างที่มีหมากเรา 3 ตัว + ว่าง 1 ช่อง |
| `opp2` | หน้าต่างที่มีหมากคู่แข่ง 2 ตัว + ว่าง 2 ช่อง |
| `opp3` | หน้าต่างที่มีหมากคู่แข่ง 3 ตัว + ว่าง 1 ช่อง |
| `center` | หมากเราในคอลัมน์กลาง − หมากคู่แข่ง |

$$\text{eval}(s) = w_1\cdot my2 + w_2\cdot my3 + w_3\cdot opp2 + w_4\cdot opp3 + w_5\cdot center$$

## 🐝 Particle Swarm Optimization

แต่ละ particle คือชุดน้ำหนัก $\mathbf{w} \in [-10, 10]^5$ เคลื่อนที่ตาม

$$v \leftarrow \omega v + c_1 r_1 (p_{best} - x) + c_2 r_2 (g_{best} - x), \qquad x \leftarrow x + v$$

| Parameter | ค่า |
|---|---|
| Particles × Iterations | 10 × 12 (+ initial) = 130 evaluations |
| Inertia $\omega$ | 0.9 → 0.4 (linear decay) |
| $c_1, c_2$ | 1.5, 1.5 |
| $v_{max}$ | 3.0 |
| Fitness | คะแนนเฉลี่ยเมื่อแข่งกับ *Teacher heuristic* และ *Hand-tuned* (32 เกม, สลับสี, random opening 2 ตา) |

ทดสอบผลจริงบน **opening ชุดใหม่ที่ไม่เคยเห็นตอน train** และค้นลึกขึ้นเป็น 4 ชั้น เพื่อตรวจ overfitting

## 🚀 วิธีรัน

**แบบง่ายที่สุด:** กดปุ่ม **Open in Colab** ด้านบน แล้ว `Runtime → Run all` (ใช้เวลาประมาณ 6–8 นาที)

**รันบนเครื่อง:**

```bash
git clone https://github.com/Dapth567/AI2-Project-connect-4.git
cd AI2-Project-connect-4
pip install -r requirements.txt
jupyter notebook AI_Project_Connect_Four_PSO.ipynb
```

> 💡 cell สุดท้ายเป็นเกมแบบโต้ตอบ — คุณเป็น `W` บอทเป็น `B` และเดินก่อน พิมพ์เลขคอลัมน์ 1–7 (พิมพ์ `q` เพื่อออก)

```
ooooooo
ooooooo
ooooooo
ooooooo
oooBooo
ooWBWoo
1234567
```

## 📁 โครงสร้าง

```
.
├── AI_Project_Connect_Four_PSO.ipynb   # notebook หลัก (ทุกส่วนอยู่ในไฟล์นี้)
├── requirements.txt                    # dependencies
└── README.md
```

## 🔭 ต่อยอดได้

- เพิ่มจำนวนเกม self-play และใช้ค่าจาก search ลึก ๆ เป็น label แทนผลจบเกม
- วนให้ NN-bot เล่นกับตัวเองแล้ว train ซ้ำแบบ AlphaZero
- เพิ่ม features ใหม่ (เช่น threat ที่แถวคู่/คี่) แล้วให้ PSO จูนใหม่
