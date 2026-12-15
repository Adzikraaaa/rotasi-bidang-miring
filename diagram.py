"""diagram.py - Diagram benda bebas silinder pada bidang miring -> output/fig/fig0_diagram_benda_bebas.png"""
import math, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Arc

th = math.radians(25)
d = (math.cos(th), -math.sin(th))      # searah lereng ke bawah (+x)
n = (math.sin(th), math.cos(th))       # normal keluar permukaan
P = (3.0, 4.0 - 3.0 * math.tan(th))    # titik kontak
R = 0.8
C = (P[0] + R * n[0], P[1] + R * n[1])

fig, ax = plt.subplots(figsize=(6.4, 4.4))
ax.plot([0, 7], [4.0, 4.0 - 7 * math.tan(th)], "k-", lw=2)                      # permukaan
ax.plot([0, 7, 7], [4.0, 4.0 - 7 * math.tan(th), 4.0 - 7 * math.tan(th)], "k-", lw=0)
ax.plot([0, 7], [4.0 - 7 * math.tan(th)] * 2, "k--", lw=0.8)                   # horizontal acuan
ax.add_patch(Circle(C, R, fill=False, lw=1.8))
ax.plot(*C, "ko", ms=3); ax.plot(*P, "ro", ms=4)
def panah(p, v, warna, label, off=(0.05, 0.05), ls="-"):
    ax.add_patch(FancyArrowPatch(p, (p[0] + v[0], p[1] + v[1]), arrowstyle="-|>", mutation_scale=12, color=warna, lw=1.6, ls=ls))
    ax.text(p[0] + v[0] + off[0], p[1] + v[1] + off[1], label, color=warna, fontsize=9)
g = 1.3
panah(C, (0, -g), "tab:green", "$Mg$", (0.08, -0.25))
panah(C, (g * math.sin(th) * math.cos(th) * 0 + 0, 0), "w", "")  # placeholder (tak terlihat)
panah(P, (1.3 * n[0], 1.3 * n[1]), "tab:blue", "$N=Mg\\cos\\theta$", (0.05, 0.05))
panah(P, (-1.5 * d[0], -1.5 * d[1]), "tab:red", "$f$ (naik lereng)", (-0.2, 0.12))
panah(C, (0.9 * d[0], 0.9 * d[1]), "tab:purple", "$a$", (0.05, -0.1), ls="--")
panah(C, (-0.7 * math.sin(th) * 0 + 0.0, 0.0), "w", "")
ax.add_patch(FancyArrowPatch((C[0]-0.45, C[1]+0.25), (C[0]+0.45, C[1]+0.25), connectionstyle="arc3,rad=-0.9", arrowstyle="-|>", mutation_scale=11, color="tab:orange", lw=1.6))
ax.text(C[0] - 0.08, C[1] + 0.42, "$\\omega$", color="tab:orange", fontsize=10)
ax.add_patch(Arc((7, 4.0 - 7 * math.tan(th)), 2.0, 2.0, theta1=180 - 25, theta2=180, color="k"))
ax.text(5.35, 4.0 - 7 * math.tan(th) + 0.12, "$\\theta$", fontsize=10)
ax.annotate("", xy=(P[0] + 3.4 * d[0], P[1] + 3.4 * d[1] + 0.3), xytext=(P[0] + 1.6 * d[0], P[1] + 1.6 * d[1] + 0.3),
            arrowprops=dict(arrowstyle="->"))
ax.text(P[0] + 3.0 * d[0], P[1] + 3.0 * d[1] + 0.45, "sumbu $x$ (+ ke bawah lereng)", fontsize=8)
ax.text(P[0] + 0.25, P[1] - 0.05, "P (titik kontak)", fontsize=7.5, color="r")
ax.text(0.0, 5.25, "Translasi: $Ma = Mg\\sin\\theta - f - c|v|v$\nRotasi: $I\\alpha = fR,\\; I=kMR^2$\n"
        "Tanpa slip: $a=R\\alpha \\Rightarrow a=\\dfrac{g\\sin\\theta}{1+k}$, $f=\\dfrac{k}{1+k}Mg\\sin\\theta$\n"
        "Syarat: $\\mu_s \\geq \\dfrac{k}{1+k}\\tan\\theta$", fontsize=8.5, va="top")
ax.set_aspect("equal"); ax.set_xlim(-0.2, 7.6); ax.set_ylim(0.3, 5.3); ax.axis("off")
ax.set_title("Diagram benda bebas: silinder menggelinding pada bidang miring")
os.makedirs("output/fig", exist_ok=True)
fig.tight_layout(); fig.savefig("output/fig/fig0_diagram_benda_bebas.png", dpi=170)
