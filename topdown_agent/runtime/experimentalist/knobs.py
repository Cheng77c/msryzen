"""Single source of truth for the TopFD and TopPIC knobs the sweep may tune.

Three registries used to disagree about what a knob is: `PARAM_CATALOG` held
bounds, `SEARCH_SPACE` decided what could be proposed, and the executor's flag
map decided what could actually run. Knobs existed in one and not the others,
so `min_shift`/`max_shift` were proposable but silently dropped before reaching
toppic — the model believed it had tested them and was handed the unchanged
result — while `proteoform_type` and `n_terminal_form` were executable but
never offered to the model at all.

Everything a knob needs is declared here once: its CLI flag, its domain, its
class, and the heuristic the reasoning stages are shown. `search_space` and the
executor both derive from this table, which makes "proposable but not runnable"
unrepresentable rather than merely discouraged.

Heuristics are written for a reader who knows mass spectrometry but not this
codebase, and cite the measurement behind them where one exists. Numbers marked
"本次基准" come from the 43-sample run in
`autosearch_result_traces/PRODUCT_AUTOSEARCH_REPORT.md` (removed in X-TIDY1; see git history).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ParamClass(str, Enum):
    TUNABLE = "tunable"
    FIXED_DATASET = "fixed_dataset"
    FIXED_INFRA = "fixed_infra"
    LOW_LEVERAGE = "low_leverage"


@dataclass(frozen=True, slots=True)
class Knob:
    """One tunable dimension, from its domain through to its CLI flag."""

    param: str
    cls: ParamClass
    flag: str | None = None
    type: str = "float"
    default: Any = None
    min: float | None = None
    max: float | None = None
    choices: tuple = ()
    #: Free-form members allowed for list-valued knobs (`-R`, `-n`).
    members: tuple = ()
    #: Shown to the reasoning stages. Says what the knob does mechanically and
    #: when moving it is expected to pay off.
    heuristic: str = ""
    #: Coarse ladder for a first pass, ordered by how often it is worth trying.
    ladder: tuple = ()
    #: Names of knobs that must be held fixed to attribute this one's effect.
    confounds: tuple = ()
    tool: str = "toppic"


_K = ParamClass

KNOBS: tuple[Knob, ...] = (
    # ---------------------------------------------------------------- 搜索灵敏度
    Knob(
        param="num_shift", cls=_K.TUNABLE, flag="--num-shift", type="int",
        default=1, min=0, max=2, choices=(0, 1, 2), ladder=(1, 2),
        heuristic=(
            "每个 PrSM 允许的未知质量偏移个数。0 表示完全不允许未预期修饰，"
            "top-down 数据里绝大多数 proteoform 带末端截断或修饰，故 0 几乎总是错的："
            "本次基准 17 组配对对照中 0 相对 1 是 0 胜 2 平 15 负（−55.5%），不要提议 0。"
            "1 是标准起点。2 允许两处偏移，适合组蛋白等高修饰样本，"
            "本次基准 17 组配对 +4.8%（7 胜 9 平 1 负），是最稳健的单一杠杆；"
            "代价是搜索空间变大、假阳性风险上升，需靠 FDR 把关。"
            "**实测其价值高度依赖其余参数**：在默认配置上由 1 提到 2 仅 +1（属噪声），"
            "而在调优后的配置上由 2 退回 1 则损失 2——"
            "不要因为它在初始配置上收益微小就放弃这条轴。"
        ),
    ),
    Knob(
        param="mass_error_tolerance", cls=_K.TUNABLE, flag="--mass-error-tolerance",
        type="int", default=10, min=1, max=50,
        ladder=(10, 5, 15, 3, 20),
        heuristic=(
            "前体与碎片质量匹配的容差（ppm），**只取整数**：TopPIC 1.8.1 用 stoi 解析，"
            "2.5 实际按 2 执行（实测 PrSM 表逐行相同）。"
            "由仪器校准状态决定，不是越小越好。"
            "过宽会引入随机匹配、在 FDR 把关下反而丢失鉴定；过窄会把校准漂移的真实谱图排除。"
            "本次基准的逐样本最优值散布在 2–20 ppm（10 ppm 12 个样本、15 ppm 9 个、5 ppm 6 个、"
            "2 ppm 5 个），**不存在普适最优值**，故必须逐样本搜索；"
            "但群体上 5 ppm 对 10 ppm 仅 8 胜 9 平 9 负（+1.7%），说明它是高方差、非普遍有效的轴，"
            "不要默认它是最强杠杆。若已从数据测得前体质量误差分布，应直接据其宽度取值而非盲搜。"
        ),
    ),
    Knob(
        param="approximate_spectra", cls=_K.TUNABLE, flag="--approximate-spectra",
        type="bool", default=False, choices=(True, False), ladder=(True,),
        heuristic=(
            "在蛋白过滤阶段使用近似谱图以提高灵敏度。开启只影响候选蛋白的召回，"
            "不放宽统计判据，因此在 FDR 固定时属于低风险增益尝试，值得早轮次试一次。"
            "对谱图数少、鉴定数偏低的样本收益最明显。"
        ),
    ),
    # ---------------------------------------------------------------- 搜索空间形状
    Knob(
        param="proteoform_type", cls=_K.TUNABLE, flag="--proteoform-type", type="list",
        default="COMPLETE,PREFIX,SUFFIX,INTERNAL",
        members=("COMPLETE", "PREFIX", "SUFFIX", "INTERNAL"),
        ladder=("COMPLETE,PREFIX,SUFFIX,INTERNAL",),
        heuristic=(
            "允许的 proteoform 类型。COMPLETE 覆盖完整序列，PREFIX/SUFFIX 覆盖 N/C 端片段，"
            "INTERNAL 覆盖蛋白内部任意片段。"
            "**保持默认全开，不要收窄。** 4 个样本的受控对照显示去掉 INTERNAL 从不获益，"
            "结果为 −1 / 0 / **−19** / 0。机理与直觉相反：INTERNAL 在 target 库里承接了大量谱图，"
            "砍掉它这些谱图转而匹配 decoy——该例 decoy 命中从 2 涨到 27，"
            "FDR 阈值收紧近 4000 倍，21 个鉴定只剩 2 个。"
            "**去掉一个类别会把它的谱图推给 decoy；在固定 FDR 下搜索空间不是越小越好。**"
            "只有在独立证据表明样本不含该类形式时才考虑收窄。"
        ),
    ),
    Knob(
        param="n_terminal_form", cls=_K.TUNABLE, flag="--n-terminal-form", type="list",
        default="NONE,NME,NME_ACETYLATION,M_ACETYLATION",
        members=("NONE", "NME", "NME_ACETYLATION", "M_ACETYLATION"),
        ladder=("NONE,NME,NME_ACETYLATION,M_ACETYLATION",),
        heuristic=(
            "允许的 N 端形式：NONE 无修饰、NME 起始甲硫氨酸切除、"
            "NME_ACETYLATION 切除后乙酰化、M_ACETYLATION 甲硫氨酸乙酰化。"
            "默认已包含全部四种，因此**放宽无空间可放**，只能收窄。"
            "收窄仅在明确知道样本 N 端状态时才有意义（例如纯化的重组蛋白），"
            "作用是缩小搜索空间、降低假阳性，不是提高召回。真核细胞裂解物不要收窄。"
        ),
    ),
    Knob(
        param="min_shift", cls=_K.TUNABLE, flag="--min-shift", type="float",
        default=-500.0, min=-5000.0, max=-100.0, ladder=(-500.0, -2000.0),
        confounds=("num_shift",),
        heuristic=(
            "未知修饰质量偏移的下界（Da），默认 −500。**要放宽，不要收窄。** "
            "实测收窄到 −200 使 PFM 由 45 降到 43；机理与缩小任何搜索空间相同——"
            "被排除的谱图转而匹配 decoy，固定 FDR 下阈值收紧，反而丢鉴定。"
            "与 max_shift 成对调整，单独动一侧无法归因；仅在 num_shift ≥ 1 时有效。"
        ),
    ),
    Knob(
        param="max_shift", cls=_K.TUNABLE, flag="--max-shift", type="float",
        default=500.0, min=100.0, max=5000.0, ladder=(500.0, 2000.0, 3000.0),
        confounds=("num_shift",),
        heuristic=(
            "未知修饰质量偏移的上界（Da），默认 +500。**效应可能很大但正负取决于样本，值得早试一次。** "
            "组蛋白样本上由 ±500 放宽到 ±2000 使 PFM 由 45 升到 49（该次运行最大的一步），"
            "放宽到 ±3000 无进一步收益，收窄到 ±200 则降到 43；"
            "而豌豆样本上同样放宽到 ±2000 却由 63 降到 60。"
            "**收益取决于样本是否真的存在大质量修饰形式，不能预判，但一次实验即可定论。** "
            "机理：默认 500 Da 排除了所有大质量修饰形式（如 N-聚糖 900–3000 Da），"
            "而缩小搜索空间会把被排除的谱图推给 decoy，固定 FDR 下反而丢鉴定。"
            "磷酸化（+80）、乙酰化（+42）等小质量修饰在默认范围内，放宽对它们无影响——"
            "**收益来自样本是否存在大质量修饰形式，早试一次即可判定。** "
            "与 min_shift 成对调整；仅在 num_shift ≥ 1 时有效。"
        ),
    ),
    # ---------------------------------------------------------------- 变量修饰
    Knob(
        param="ptm_strategy", cls=_K.TUNABLE, flag=None, type="symbolic",
        default="unknown_only",
        heuristic=(
            "变量修饰策略。unknown_only 不提供修饰清单，完全依赖 num_shift 的未知偏移去解释质量差，"
            "好处是不需要先验、坏处是偏移无法定位到具体残基，且每个偏移都消耗一个 shift 名额。"
            "优先用基线偏移证据逐级组合 `variable_ptms`（把高频未知偏移转为已知变量修饰），"
            "仅在样本背景明确且缺乏偏移证据时再用场景组合 `ptm_strategy`，从而为真正未知部分保留 shift 名额。"
            "给出具体修饰清单对组蛋白（乙酰化/甲基化）、磷酸化富集样本收益最大。"
            "**本次基准中 588 次搜索有 583 次停留在 unknown_only，该轴几乎未被探索，"
            "是当前最大的未测空间。**"
        ),
    ),
    Knob(
        param="variable_ptms", cls=_K.TUNABLE, flag=None, type="symbolic",
        default=None, confounds=("num_shift",),
        heuristic=(
            "显式指定一组变量修饰，取值为词典中原子修饰 id 以 `+` 连接，"
            "例如 `methyl+dimethyl+trimethyl`。它取代 ptm_strategy 的场景组合，"
            "让修饰组合本身成为可搜索的维度。优先根据质量偏移、残基定位和实验背景选择："
            "组蛋白可关注乙酰化和甲基化，磷酸化富集样本可考虑磷酸化；"
            "仅有质量偏移时仍需进一步确认候选，避免盲目添加。"
            "显式声明常见修饰可为未知偏移保留 num_shift 名额；"
            "存在多重共修饰迹象时，变量修饰尤其值得尝试。"
            "变量修饰会扩大组合搜索空间，增加耗时和候选匹配；目标与 decoy 的变化"
            "可能影响固定 FDR 下的结果，修饰越多并不保证鉴定越多。"
            "建议与 unknown_only 在相同输入、数据库及筛选条件下比较，"
            "按通过 FDR 的鉴定数与结果质量评估；不要用 TopPIC 表头的过滤前数量判断收益。"
        ),
    ),
    Knob(
        param="variable_ptm_num", cls=_K.TUNABLE, flag="--variable-ptm-num", type="int",
        default=3, min=1, max=5, ladder=(3, 1, 5), confounds=("ptm_strategy",),
        heuristic=(
            "单个 PrSM 允许的变量修饰个数上限，默认 3。"
            "**仅在 ptm_strategy 提供了变量修饰清单时才有作用**，unknown_only 下调它没有意义。"
            "调高允许多重修饰共存（组蛋白常见），代价是组合爆炸导致耗时上升与假阳性增加。"
        ),
    ),
    Knob(
        param="miscore_threshold", cls=_K.TUNABLE, flag="--miscore-threshold", type="float",
        default=0.15, min=0.0, max=1.0, ladder=(0.15, 0.05, 0.4),
        confounds=("num_shift",),
        heuristic=(
            "修饰定位打分阈值，默认 0.15，用于过滤未知偏移的定位结果。"
            "需配合 `-B/--local-ptm-file-name`（执行器自动生成 `local_ptm_mod.txt`，与 `-b` 的 `ptm_mod.txt` 无关）；"
            "调低保留更多定位不确定的修饰形式，调高只保留定位可靠的。"
            "它影响的是修饰表征质量而非鉴定数量，仅在 num_shift ≥ 1 且关注修饰定位时才值得动；"
            "若目标只是最大化 proteoform 计数，这不是有效杠杆。"
        ),
    ),
    # ---------------------------------------------------------------- 与指标耦合，谨慎
    Knob(
        param="proteoform_error_tolerance", cls=_K.LOW_LEVERAGE,
        flag="--proteoform-error-tolerance", type="float",
        default=1.2, min=0.1, max=20.0,
        heuristic=(
            "把多张谱图的 PrSM 聚类成同一个 proteoform 时的质量容差（Da），默认 1.2。"
            "**这是一个报告口径旋钮，不是发现旋钮**：调小会把本属同一 proteoform 的 PrSM 拆成多个，"
            "在不新增任何鉴定的情况下抬高 proteoform 计数——即直接操纵优化指标本身。"
            "本次基准 9 组受控对照中它对通过数零影响（0.5 与 10 Da 结果完全相同），"
            "因为这批数据每个 proteoform 的 PrSM 本就稀疏。"
            "除非明确要调整报告口径，否则保持默认。"
        ),
    ),
    # ---------------------------------------------------------------- 数据决定
    Knob(
        param="activation", cls=_K.FIXED_DATASET, flag="--activation", type="str",
        default="FILE", choices=("CID", "ETD", "HCD", "UVPD", "FILE"),
        heuristic="碎裂方式由采集决定，应从数据文件读取（FILE）。人为改写会导致碎片离子类型错配。",
    ),
    Knob(
        param="fixed_mod", cls=_K.TUNABLE, flag="--fixed-mod", type="str",
        default=None, choices=(None, "C57", "C58"), ladder=("C57",),
        heuristic=(
            "半胱氨酸固定修饰：C57 碘乙酰胺烷基化、C58 碘乙酸烷基化、不设则视为游离巯基。"
            "它由样品前处理决定，但**公开数据集往往不记载是否烷基化**，此时它是一个真实的二元待测量："
            "若样品实际烷基化而未声明，每个半胱氨酸差 +57.02 Da，这些质量差只能靠未知偏移去解释，"
            "既消耗 num_shift 名额又可能直接匹配失败。反之若未烷基化却声明 C57，会给每个半胱氨酸"
            "凭空加质量，后果同样严重。**因此只在两种情况下试：前处理未知，且库中蛋白确实含半胱氨酸**；"
            "组蛋白等半胱氨酸稀少的样本试它没有意义。"
        ),
    ),
    Knob(
        param="num_combined_spectra", cls=_K.FIXED_DATASET, flag="--num-combined-spectra",
        type="int", default=1, min=1, max=10,
        heuristic="仅用于交替碎裂模式合并谱图对/三元组，由采集方式决定。",
    ),
    # ---------------------------------------------------------------- 协议锁定
    Knob(param="spectrum_cutoff_type", cls=_K.FIXED_INFRA, flag="--spectrum-cutoff-type",
         type="str", default="FDR", heuristic="统计判据由对照协议锁定为 FDR 1%，改动会使各轮不可比。"),
    Knob(param="spectrum_cutoff_value", cls=_K.FIXED_INFRA, flag="--spectrum-cutoff-value",
         type="float", default=0.01, heuristic="同上。"),
    Knob(param="proteoform_cutoff_type", cls=_K.FIXED_INFRA, flag="--proteoform-cutoff-type",
         type="str", default="FDR", heuristic="同上。"),
    Knob(param="proteoform_cutoff_value", cls=_K.FIXED_INFRA, flag="--proteoform-cutoff-value",
         type="float", default=0.01, heuristic="同上。"),
    Knob(param="decoy", cls=_K.FIXED_INFRA, flag="--decoy", type="bool", default=True,
         heuristic="FDR 估计所需，协议锁定。"),
    Knob(param="keep_decoy_ids", cls=_K.FIXED_INFRA, flag="--keep-decoy-ids", type="bool",
         default=True, heuristic="保留 decoy 命中以便核算实际 FDR，协议锁定。"),
    Knob(param="no_topfd_feature", cls=_K.FIXED_INFRA, flag="--no-topfd-feature", type="bool",
         default=False, heuristic="是否使用 TopFD feature 文件，由输入形态决定。"),
    Knob(param="lookup_table", cls=_K.FIXED_INFRA, flag="--lookup-table", type="bool",
         default=False,
         heuristic=(
             "改用查表法计算 p 值/E 值。它替换的是统计打分机制本身，"
             "会使前后轮次的显著性不可比，且把 mass_error_tolerance 限制在 {5,10,15}；"
             "为保持各轮可比性锁定为关闭。"
         )),
    Knob(param="threads", cls=_K.FIXED_INFRA, flag="--thread-number", type="int",
         default=1, heuristic="计算资源配置，与鉴定结果无关。"),
)

KNOB_BY_NAME: dict[str, Knob] = {k.param: k for k in KNOBS}


# TopFD 1.8.1. Defaults are the binary's own (`topfd --help`), not
# `PARAM_CATALOG['topfd']`, which disagrees on three of them (MS1 S/N 3 not 1.5,
# MS/MS S/N 1 not 3, max mass 50,000 not 70,000). A sweep's baseline passes no
# flag at all, so a default that differs from the binary's would make the first
# "change" a no-op, or the baseline something the binary never ran.
TOPFD_KNOBS: tuple[Knob, ...] = (
    Knob(
        param="ms_two_sn_ratio", cls=_K.TUNABLE, flag="--ms-two-sn-ratio", tool="topfd",
        default=1.0, min=0.5, max=5.0, ladder=(1.0, 2.0, 3.0),
        heuristic=(
            "MS/MS 谱图的信噪比阈值，低于它的峰不参与碎片 envelope 反卷积。默认 1 已是高召回设置"
            "（知识卡的「标准协议」即 SN=1），所以放宽空间很小，主要方向是调高去噪："
            "噪声峰多、每谱峰数中位数很高（> 200）时调高能减少随机匹配；"
            "每谱峰数本就偏低时调高只会丢真实碎片。它只改 MS2 碎片，不改前体与 feature。"
        ),
    ),
    Knob(
        param="ms_one_sn_ratio", cls=_K.TUNABLE, flag="--ms-one-sn-ratio", tool="topfd",
        default=3.0, min=0.5, max=10.0, ladder=(3.0, 1.5, 5.0),
        heuristic=(
            "MS1 谱图的信噪比阈值，决定哪些前体峰进入 proteoform feature 检测。"
            "调低会检出更多低丰度 feature、让更多 MS2 关联到前体（看 feature_linked_ratio），"
            "但也会引入噪声 feature 与错误的前体质量；调高相反。"
            "低丰度样本、feature_linked_ratio 偏低时先试调低。"
        ),
    ),
    Knob(
        param="ecscore_cutoff", cls=_K.TUNABLE, flag="--ecscore-cutoff", tool="topfd",
        default=0.1, min=0.0, max=0.9, ladder=(0.1, 0.0, 0.3),
        heuristic=(
            "proteoform feature 的 ECScore 下限，低于它的 feature 被丢弃。"
            "调到 0 保留全部 feature（召回优先），调高只留高置信 feature。"
            "它改变的是前体质量来源：被丢弃 feature 的 MS2 会退回附加搜索或失去前体。"
        ),
    ),
    Knob(
        param="env_cnn_cutoff", cls=_K.TUNABLE, flag="--env-cnn-cutoff", tool="topfd",
        default=0.0, min=0.0, max=0.9, ladder=(0.0, 0.2, 0.5),
        heuristic=(
            "按 EnvCNN 得分过滤 MS/MS 里的低质量同位素 envelope，默认 0 不过滤。"
            "调高去掉噪声 envelope、减少随机碎片匹配，代价是丢弃弱的真实碎片；"
            "只在使用默认 EnvCNN 打分（未开 use_msdeconv）时有意义。"
        ),
        confounds=("use_msdeconv",),
    ),
    Knob(
        param="mz_error", cls=_K.TUNABLE, flag="--mz-error", tool="topfd",
        default=0.02, min=0.005, max=0.05, ladder=(0.02, 0.01, 0.03),
        heuristic=(
            "反卷积时峰的 m/z 容差，由仪器分辨率与校准决定。高分辨 Orbitrap 数据可收紧到 0.01；"
            "放宽会把相邻同位素峰错配进 envelope。与 TopPIC 的 mass_error_tolerance 是两层不同的容差。"
        ),
    ),
    Knob(
        param="max_charge", cls=_K.TUNABLE, flag="--max-charge", tool="topfd", type="int",
        default=30, min=10, max=60, ladder=(30, 45),
        heuristic=(
            "前体与碎片的最高电荷。默认 30 适合变性蛋白；native MS、抗体、大复合物会超出，"
            "超出的 envelope 被截断，下游鉴定跟着掉。常规样本调高只增加计算与噪声 envelope，"
            "只在样本上下文确实含高电荷大蛋白时试。"
        ),
    ),
    Knob(
        param="max_mass", cls=_K.TUNABLE, flag="--max-mass", tool="topfd",
        default=50000.0, min=10000.0, max=100000.0, ladder=(50000.0, 70000.0),
        heuristic=(
            "前体与碎片的最高单同位素质量（Da），默认 50,000。与 max_charge 同理：只在样本含"
            "大于 50 kDa 的完整蛋白时放宽才有收益。"
        ),
    ),
    Knob(
        param="min_scan_number", cls=_K.TUNABLE, flag="--min-scan-number", tool="topfd",
        type="int", default=1, min=1, max=3, choices=(1, 2, 3), ladder=(1, 2),
        heuristic=(
            "一个 proteoform feature 至少要在几张 MS1 扫描中出现。默认 1 召回最高；"
            "调到 2 或 3 去掉只出现一次的噪声 feature，适合 MS1 采样密集、噪声 feature 多的数据。"
        ),
    ),
    Knob(
        param="use_msdeconv", cls=_K.TUNABLE, flag="--msdeconv", tool="topfd", type="bool",
        default=False, choices=(True, False), ladder=(True,),
        heuristic=(
            "改用 MS-Deconv 得分给同位素 envelope 排序（默认 EnvCNN）。两种打分器对不同数据各有优劣，"
            "无法预判，一次配对对照即可定论。开启后 env_cnn_cutoff 不再起作用。"
        ),
    ),
    Knob(
        # TopFD 1.8.1 lists `--disable-frag-num-filtering` in its help but its parser
        # rejects the long form ("unrecognised option", rc=1); only `-d` works.
        param="disable_frag_num_filtering", cls=_K.TUNABLE, flag="-d",
        tool="topfd", type="bool", default=False, choices=(True, False), ladder=(True,),
        heuristic=(
            "关闭「按估计碎片离子数过滤 MS/MS envelope」。关闭后每谱保留更多 envelope，"
            "召回上升、噪声也上升；每谱峰数偏低时值得一试。"
        ),
    ),
    Knob(
        param="single_scan_noise", cls=_K.TUNABLE, flag="--single-scan-noise", tool="topfd",
        type="bool", default=False, choices=(True, False), ladder=(True,),
        heuristic=(
            "feature 检测用单张 MS1 扫描的噪声水平过滤低强度峰（默认用整张 LC-MS 图的噪声水平）。"
            "强度随梯度变化很大的数据上可能检出更多 feature。"
        ),
    ),
    Knob(
        param="precursor_window", cls=_K.LOW_LEVERAGE, flag="--precursor-window", tool="topfd",
        default=3.0, min=1.0, max=6.0,
        heuristic="默认前体隔离窗宽度（m/z）。输入文件自带隔离窗信息时被忽略——Thermo mzML 通常自带，故一般无效。",
    ),
    Knob(
        param="split_intensity_ratio", cls=_K.LOW_LEVERAGE, flag="--split-intensity-ratio",
        tool="topfd", default=2.5, min=1.0, max=10.0,
        heuristic="把一个 feature 拆成两个所需的强度比。只影响 feature 边界，对鉴定数的作用很间接。",
    ),
    Knob(
        param="disable_additional_feature_search", cls=_K.LOW_LEVERAGE,
        flag="--disable-additional-feature-search", tool="topfd", type="bool", default=False,
        heuristic="关闭对无 feature 的 MS/MS 的附加 feature 搜索。附加搜索是召回机制，关闭通常只会丢鉴定。",
    ),
    Knob(
        param="activation", cls=_K.FIXED_DATASET, flag="--activation", tool="topfd",
        type="str", default="FILE", choices=("CID", "ETD", "HCD", "MPD", "UVPD", "FILE"),
        heuristic="碎裂方式由采集决定，从数据文件读取（FILE）。",
    ),
    Knob(
        param="missing_level_one", cls=_K.FIXED_DATASET, flag="--missing-level-one",
        tool="topfd", type="bool", default=False,
        heuristic="输入文件没有 MS1 时必须开启；由数据决定，不是调参对象。",
    ),
    Knob(param="threads", cls=_K.FIXED_INFRA, flag="--thread-number", tool="topfd",
         type="int", default=1, heuristic="计算资源配置，与反卷积结果无关。"),
    Knob(param="skip_html_folder", cls=_K.FIXED_INFRA, flag="--skip-html-folder", tool="topfd",
         type="bool", default=False, heuristic="只影响可视化产物，由执行层决定。"),
)

TOOLS: tuple[str, ...] = ("topfd", "toppic")

_BY_TOOL: dict[str, dict[str, Knob]] = {
    "toppic": KNOB_BY_NAME,
    "topfd": {k.param: k for k in TOPFD_KNOBS},
}


def knobs_for(tool: str) -> tuple[Knob, ...]:
    """Every knob registered for ``tool`` (empty for an unknown tool)."""
    return tuple(_BY_TOOL.get(tool, {}).values())


def get(tool: str, param: str) -> Knob | None:
    """The knob ``param`` of ``tool``. Names are only unique within a tool —
    both tools have `threads` and `activation`."""
    return _BY_TOOL.get(tool, {}).get(param)


def tunable(tool: str = "toppic") -> tuple[Knob, ...]:
    return tuple(k for k in knobs_for(tool) if k.cls is ParamClass.TUNABLE)


def class_of(param: str, tool: str = "toppic") -> ParamClass | None:
    k = get(tool, param)
    return k.cls if k else None


def flag_of(param: str, tool: str = "toppic") -> str | None:
    k = get(tool, param)
    return k.flag if k else None


def executable(param: str, tool: str = "toppic") -> bool:
    """Whether the executor can turn this knob into a command-line argument.

    `ptm_strategy` is executable without a flag of its own: it resolves to a
    variable-modification file passed via `--variable-ptm-file-name`.
    """
    k = get(tool, param)
    if k is None:
        return False
    return k.flag is not None or k.type == "symbolic"


__all__ = [
    "ParamClass", "Knob", "KNOBS", "KNOB_BY_NAME", "TOPFD_KNOBS", "TOOLS",
    "knobs_for", "get", "tunable", "class_of", "flag_of", "executable",
]
