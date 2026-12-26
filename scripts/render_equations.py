"""Render readable mathematical notation for the PDF; Markdown retains plain-text equations."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
out = ROOT / 'report/equations'
out.mkdir(parents=True, exist_ok=True)
blocks = [
    [r'$A=D_u^{-1/2} R D_i^{-1/2}$',
     r'$E_u^{(l)}=A E_i^{(l-1)},\quad E_i^{(l)}=A^{\mathsf{T}}E_u^{(l-1)}$',
     r'$E_u=\sum_{l=0}^{L}E_u^{(l)},\quad E_i=\sum_{l=0}^{L}E_i^{(l)}$',
     r'$\widehat{y}_{ui}=E_u[u]^{\mathsf{T}}E_i[i]$'],
    [r'$\widehat{A}=U_q S_q V_q^{\mathsf{T}}$',
     r'$G_u^{(l)}=(U_qS_q)\left[V_q^{\mathsf{T}}E_i^{(l-1)}\right]$',
     r'$G_i^{(l)}=(V_qS_q)\left[U_q^{\mathsf{T}}E_u^{(l-1)}\right]$',
     r'$G_u=E_u^{(0)}+\sum_{l=1}^{L}G_u^{(l)},\quad G_i=E_i^{(0)}+\sum_{l=1}^{L}G_i^{(l)}$'],
    [r'$\mathcal{L}_{\rm BPR}=\operatorname{mean}_{(u,i,j)}\ \operatorname{softplus}(\widehat{y}_{uj}-\widehat{y}_{ui})$',
     r'$\mathcal{L}_{\rm CL}^{u}=\operatorname{mean}_u\left[\log\sum_{v=1}^{M}\exp\left(\frac{G_u[u]^{\mathsf{T}}E_u[v]}{\tau}\right)\right.$',
     r'$\qquad\qquad\qquad\left.-\operatorname{clip}\left(\frac{G_u[u]^{\mathsf{T}}E_u[u]}{\tau},-5,5\right)\right]$',
     r'$\mathcal{L}=\mathcal{L}_{\rm BPR}+\lambda_{\rm CL}(\mathcal{L}_{\rm CL}^{u}+\mathcal{L}_{\rm CL}^{i})$',
     r'$\qquad+\lambda_{\rm reg}\left(\|E_u^{(0)}\|_F^2+\|E_i^{(0)}\|_F^2\right)$'],
]
for number, lines in enumerate(blocks, 1):
    fig = plt.figure(figsize=(7.0, len(lines)*.57))
    for i, line in enumerate(lines):
        fig.text(.04, .87-i*.72/(len(lines)-1), line, fontsize=13, va='center', color='#172D40')
    fig.savefig(out / f'equation_{number}.png', dpi=220, facecolor='white')
    plt.close(fig)
print('Rendered', len(blocks), 'equation blocks')
