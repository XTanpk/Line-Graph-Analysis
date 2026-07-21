from pathlib import Path

import matplotlib.pyplot as plt

x = [50, 75, 100, 125, 150]

fig, ax = plt.subplots(figsize=(7, 5), dpi=100)
ax.plot(x, [577, 580, 578, 571, 560], color="#83b9f5", marker="^",
        linewidth=3, markersize=6, label="Aluminum Alloy")
ax.plot(x, [768, 779, 769, 757, 753], color="#86e8a6", marker="o",
        linewidth=3, markersize=6, label="Titanium Alloy")
ax.plot(x, [540, 552, 561, 570, 580], color="#ff9292",
        linewidth=3, label="Magnesium Alloy")
ax.plot(x, [595, 652, 678, 731, 753], color="#c3afff", linestyle="-.",
        linewidth=3, label="High-Entropy Alloy")

ax.set_title("Effect of Aging Time on Tensile Strength of Different Alloys", fontsize=12)
ax.set_xlabel("Aging Time (min)")
ax.set_ylabel("Tensile Strength (MPa)")
ax.set_xlim(46, 155)
ax.set_ylim(528, 791)
ax.set_xticks([60, 80, 100, 120, 140])
ax.set_yticks([550, 600, 650, 700, 750])
ax.grid(axis="y", color="black", linewidth=0.8)
ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=True)

fig.tight_layout()
output = Path(__file__).parent / "output" / "2001_chinese.png"
output.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(output, bbox_inches="tight")
print(output.resolve())

# Chart 2: Sintering temperature and hardness
temperature = [900, 1000, 1100, 1200, 1300]
fig2, ax2 = plt.subplots(figsize=(7, 5), dpi=100)
ax2.plot(temperature, [320, 345, 372, 390, 382], color="#83b9f5", marker="^",
         linewidth=3, markersize=6, label="Alumina Ceramic")
ax2.plot(temperature, [410, 438, 465, 482, 475], color="#86e8a6", marker="o",
         linewidth=3, markersize=6, label="Silicon Nitride")
ax2.plot(temperature, [285, 312, 340, 358, 370], color="#ff9292",
         linewidth=3, label="Zirconia Ceramic")
ax2.plot(temperature, [350, 365, 395, 430, 455], color="#c3afff", linestyle="-.",
         linewidth=3, label="Ceramic Composite")
ax2.set_title("Effect of Sintering Temperature on Vickers Hardness", fontsize=12)
ax2.set_xlabel("Sintering Temperature (°C)")
ax2.set_ylabel("Vickers Hardness (HV)")
ax2.set_xticks(temperature)
ax2.set_ylim(260, 500)
ax2.grid(axis="y", color="black", linewidth=0.8)
ax2.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=True)
fig2.tight_layout()
output2 = output.parent / "materials_hardness.png"
fig2.savefig(output2, bbox_inches="tight")
print(output2.resolve())

# Chart 3: Heat-treatment temperature and elongation
heat_temperature = [300, 350, 400, 450, 500]
fig3, ax3 = plt.subplots(figsize=(7, 5), dpi=100)
ax3.plot(heat_temperature, [12.0, 13.5, 15.2, 14.6, 13.1], color="#83b9f5", marker="^",
         linewidth=3, markersize=6, label="Low-Carbon Steel")
ax3.plot(heat_temperature, [18.0, 19.4, 21.1, 22.0, 21.5], color="#86e8a6", marker="o",
         linewidth=3, markersize=6, label="Stainless Steel")
ax3.plot(heat_temperature, [8.5, 10.2, 12.8, 15.1, 16.7], color="#ff9292",
         linewidth=3, label="Titanium Alloy")
ax3.plot(heat_temperature, [10.0, 12.7, 16.0, 19.3, 21.8], color="#c3afff", linestyle="-.",
         linewidth=3, label="Nickel-Based Alloy")
ax3.set_title("Effect of Heat-Treatment Temperature on Elongation", fontsize=12)
ax3.set_xlabel("Heat-Treatment Temperature (°C)")
ax3.set_ylabel("Elongation (%)")
ax3.set_xticks(heat_temperature)
ax3.set_ylim(6, 24)
ax3.grid(axis="y", color="black", linewidth=0.8)
ax3.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=True)
fig3.tight_layout()
output3 = output.parent / "materials_elongation.png"
fig3.savefig(output3, bbox_inches="tight")
print(output3.resolve())
