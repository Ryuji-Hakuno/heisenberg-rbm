# Overview
・1次元のHeisenberg模型の基底状態を制限ボルツマンマシン(RBM)を用いて求める  
・厳密な基底状態とRBMによって求めた基底状態を比較する  
・複素数パラメータを用いることで波動関数の位相（符号）を学習できるように実装  

---

## Heisenberg Hamiltonian

今回考える1次元のHeisenberg模型は次のように与えられる。

$$H = J\sum_{\braket{ij}}(S_{i}^x S_{j}^x+S_{i}^y S_{j}^y+S_{i}^z S_{j}^z)$$

$\braket{ij}$
は最近接の
$ij$について和をとることを表す。  
Heisenberg模型は局在電子系の磁性などを記述する際によく用いられる。  
以下のハミルトニアンで与えられるようなIsing模型では 相互作用が $z$ 方向成分に限られるため、基底状態は通常単純な Néel 状態をとる。 これに対し Heisenberg模型では $x$ および $y$ 方向の交換相互作用が存在するため、基底状態は単純な Néel 状態にはならない。 また2次元、3次元Heisenberg模型ではスピン回転対称性の自発的破れに起因する連続的なマグノン励起が現れるが、そのような励起はIsing模型では見られない。

$$H = J\sum_{\braket{ij}}S_{i}^z S_{j}^z$$


---

## Method

$v_{i}=2S_{i}=\pm1\quad(i=1,2,\cdots, N)$を考えている系(可視層)のスピン、
$h_{j}=\pm1\quad(i=1,2,\cdots, M)$を隠れ層のスピンとして次のようなエネルギーを考える。

$$
    E(\{v_i\},\{h_j\})=-\sum_{i}a_{i}v_{i}-\sum_{j}b_{j}h_{j}-\sum_{ij}W_{ij}v_{i}h_{j}
$$

$a_{i}$,
$b_{j}$はバイアスを表すパラメータ、
$W_{ij}$は可視層と隠れ層の結合を表すパラメータ。
このエネルギーにおけるボルツマン分布を考える。
隠れ層の間に結合がないので
$h_{j}$に関する和を解析的にとることができる。  
制限ボルツマンの試行波動関数は次にようにボルツマン分布に比例すると考える。

$$
    \psi_{\gamma}(x)\propto\sum_{\{h_j\}}\exp(-E)=\exp(\sum_{i}{a_{i}v_i})\prod_{j}2\cosh(b_j+\sum_{i}{W_{ij}v_i})
$$

ここで、
$x=v_{1},v_{2},\cdots,v_{N}$ 及び 
$\gamma=\{W_{ij},a_{i},b_{j}\}$はそれぞれ可視層のスピン、パラメータのセットである。
パラメータの更新には最急降下法を用いる。
$W_{ij}$に関しては次のように計算される。

$$
\begin{aligned}
    &W_{ij}\rightarrow W_{ij}-\eta\partial_{W_{ij}}E\\
    &E_\mathrm{loc}(x)=\sum_{x'}\frac{\bra{x}H\ket{x'}}{\psi_{\gamma}(x)}\psi_{\gamma}(x')\\
    &O^{\gamma}_{W_{ij}}(x)=\partial_{W_{ij}}\ln{\psi^\star_{\gamma}}(x)\\
    &\partial_{W_{ij}}E=\braket{O^{\gamma}_{W_{ij}}(x)E_\mathrm{loc}(x)}-\braket{O^{\gamma}_{W_{ij}}(x)}
    \braket{E_\mathrm{loc}(x)}
\end{aligned}
$$

ここで、
$\braket{}$は波動関数に関する統計平均を表す。

$$
\begin{aligned}
    &\braket{\cdots}=\sum_{x}(\cdots)p(x)\\
    &p(x)=\frac{|\psi(x)|^2}{\sum_{x'}|\psi(x')|^2}
\end{aligned}
$$

$a_{i}$,
$b_{j}$の微分に関しても同様である。

各パラメータにおける微分は次のように計算できる。

$$
\begin{aligned}
    &\theta_j=b_j+\sum_{i}W_{ij}(2S^{z}_{i})\\
    &\partial_{W_{ij}}\ln\psi_\gamma=2S^z_{i}\tanh(\theta_j)\\
    &\partial_{b_{j}}\ln\psi_\gamma=\tanh(\theta_j)\\
    &\partial_{a_{i}}\ln\psi_\gamma=2S^z_{i}
\end{aligned}
$$

---

## Directory structure

```
.
└── RBM_for_GitHub
    ├── README.md
    ├── run_example.py
    ├── GS.png
    ├── his.png
    └── heisenberg_rbm
        ├── __init__.py
        ├── hamiltonian.py
        ├── rbm_wavefunction.py
        └── train_rbm.py
    
```

---

## How to run
```
python run_example.py
```
を実行  
実行すると GS.png と his.png が生成される

---

## Requirements
実行環境 Python 3.10.5

ライブラリ  
numpy  

---

## Result
### 厳密対角化で求めた基底状態と制限ボルツマンマシンを用いて求めた基底状態の比較  
![test](GS.png)  
計算条件  
*N=8*  
*M=8N(=64)*  
*Iteration 4200*  
*Learning rate*
$10^{-3}$

### 学習によってエネルギーが基底状態に近づいていく様子  
![test](his.png)

---

## Reference

[野村 悠祐, 山地 洋平, 今田 正俊「機械学習を用いて量子多体系を表現する」日本物理学会誌 2019 年 74 巻 2 号 p. 72-81](https://www.jstage.jst.go.jp/article/butsuri/74/2/74_72/_article/-char/ja/)  
[Giuseppe Carleo and Matthias Troyer "Solving the quantum many-body problem with artificial neural networks" Science, 355, 6325 (2017)](https://www.science.org/doi/10.1126/science.aag2302)  
[Yusuke Nomura, Andrew S. Darmawan, Youhei Yamaji, and Masatoshi Imada "Restricted Boltzmann machine learning for solving strongly correlated quantum systems" Phys. Rev. B 96, 205152 (2017)](https://journals.aps.org/prb/abstract/10.1103/PhysRevB.96.205152)

---

## License


本リポジトリは MIT License の下で公開しています。
