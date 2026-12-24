# P1-2 引用定位与 LLM-Judge 抽检报告
- 日期：2026-12-24  
- 配套基线：`experiments/baseline_p1_2.json`；配套抽检表：`experiments/p1_2_human_audit.csv`（UTF-8 BOM，Excel 可直接打开）

## 1. 审阅主体与真实性声明（重要）

- **模板行（49 行）**：取 Run B（`hybrid + rerank` + 引用 + claim judge）冻结 test 全部 49 题，`人工判定` 与 `人工备注` **全部留空**，供维护者本人审阅填写。
- **审阅样例行（16 行）**：追加在 CSV 末尾，从 Run B 抽 11 题（9 道库内回答 + 1 道库内剩余误拒 `q-0081` + 1 道 OOD）与 Run A（`hybrid` 无 Rerank + 引用 + claim judge）抽 5 题（半拒答、文献编号冲突、跨块引用等代表案例），由 **AI 助手逐条打开引用原文片段核对事实主张与引用编号** 后填写。
- **明确披露**：样例行属于 **AI 对照引用原文的辅助核查，不是第三方人类盲标，也不能冒充维护者本人的人工标注**；`记录来源` 列已逐行标明。如需在简历或对外材料中表述为“本人人工抽检”，请先由你本人在 CSV 留空模板行中亲自复核填写后再使用该表述。

## 2. 引用解析器 bug 的发现与留痕

- Run A 首次运行报“非拒答无越界引用率 96.7%（1/30 越界）”，定位到 `q-0047`：题干为《文献[67]为了避免模型泄露……》，模型复述题干 `文献[67]` 并正确标注上下文引用 `[3]`；原正则把 `文献[67]` 里的 `67` 当成上下文引用编号判为越界。
- 处理（按预注册只修 bug、不改判据）：`src/citations.py` 的 `_CITE_BRACKET_RE` 增加 `(?<!文献)(?<!论文)` 负向后顾，补充回归单测；**不改写原始回答**，对已生成答案离线纯函数重算引用校验。
- 修复前后：Run A 非拒答无越界引用率 **96.7% → 100.0%**，库内无越界率 **97.4% → 100.0%**；Run B 从运行起即使用修复后解析器，两项指标原生即为 **100.0% / 100.0%**。

## 3. 抽检结果汇总与一致性观察

- 审阅样例数：**16 题**（覆盖中英文、多跳、口语化、文献编号歧义、半拒答、纯拒答与 OOD）。判定分布：`{'supported': 16}`。
- **真实引用编号合法性**：16/16 模型标注的上下文引用编号均落在 `1..4` 内且指向对应文本块（0 条模型编造越界引用、0 条错引 `wrong_citation`）。
- **与 claim judge faithfulness 维度一致性**：16/16 在“所述事实是否被引用上下文支撑”上审阅与 judge 一致。注意其中含 **2 条纯拒答零事实主张样本**（`q-0081`、`q-0041`），其 `supported` 判定仅指“没有夹带虚假事实陈述”，不代表回答了用户问题（`q-0081` 的 judge relevance 仅 2 分）。
- **关键机制观察**：
  1. **“faithfulness=5.0”不能等同于“回答正确”**：纯拒答因没有事实主张按代码约定记 5.0（Run B 有 1 道、Run A 有 5 道 `no_factual_claims`），把 Run B 平均 faith 推到 5.000，但 `q-0081` 仍未回答出库内答案。因此报告必须并列给出 `mean_unsupported_claim_ratio_with_claims`（有事实主张样本的未支撑比例）与 `effective_answer_rate_rel_ge4_and_not_refused`（rel≥4 且未拒答的有效回答率）。
  2. **跨块截断句拼接**：`q-0071` 的证据句被 500 字符硬切在 `enabl` 处断开，分布在相邻 chunk 43/44；Rerank 把两块都送进 Top-4，模型正确同引 `[1, 2]` 合并作答。这说明“单块包含完整 evidence_quote”的离线字符串指标会因硬切边界漏算真实成功。
  3. **引用合法 ≠ 回答了问题**：Run A 的 `q-0025`、`q-0060` 引用的子句本身都真实有依据（faith=5），但只给了周边信息、没正面答全问题（半拒答，judge rel=3）。拆分 relevance（只看问题+回答）与 faithfulness（只看资料+回答）正好把这两件事分清。
  4. **剩余唯一误拒 `q-0081` 属检索漏召**：其 Top-4 上下文未包含 `Textual backdoor attacks are designed to introduce targeted vulnerabilities...` 定义句（证据句还含 PDF 断词 `mod- els`），模型在只有相关工作与防御段落时选择诚实拒答，符合安全预期；根因留给 P1-3 阈值与查询侧优化。

## 4. 逐题审阅明细

| 臂 | 题号 | 类型 | judge rel / faith | 引用编号（修复后重算） | 审阅判定 | 审阅备注 |
|---|---|---|---|---|---|---|
| RunB rerank | q-0005 | multi_hop | 5 / 5.0 | [1, 2] | supported | 结论（归一化后余弦=内积）在[1]与[2]均逐字出现，引用编号与映射完全正确；与 judge 判定一致。 |
| RunB rerank | q-0038 | single_hop | 5 / 5.0 | [1, 4] | supported | 6 条主张逐条在[1]（LoRA 适用场景与互补段）和[4]（两类问题：私有数据、训练截止后新信息）核实成立；Rerank 后由误拒变为准确完整回答。 |
| RunB rerank | q-0047 | single_hop | 5 / 5.0 | [1] | supported | [1]对应 chunk 52 原文明确写“引入了一个监管者共同托管模型”；模型正确用[1]标上下文、把题干文献编号[67]留在正文，编号未混淆。 |
| RunB rerank | q-0071 | single_hop | 5 / 5.0 | [1, 2] | supported | 证据句被 500 字硬切拆在[1]末尾（enabl）与[2]开头（to change the parameters...different behaviors），两块联合完全支撑答案；模型同标[1,2]拼接合理（单块字符串检索漏检属切块边界伪阴性）。 |
| RunB rerank | q-0072 | colloquial | 5 / 5.0 | [1, 2] | supported | 两点原因（GeLU 负值接近 0 影响有限、已训练模型直接替换影响 utility）与结论均逐字见于[2]，[1,2]引用合法；由原先纯拒答修复为准确回答。 |
| RunB rerank | q-0081 | single_hop | 2 / 5.0 | [] | supported | 纯拒答零事实主张，拒答声明本身无虚假内容（supported 仅指忠实度维度，非答对问题）；judge 给 rel=2 准确识别未回应。核查其 4 个 Top-4 块为相关工作/样例表/参考文献/防御段，确无“designed to introduce targeted vulnerabilities”定义句，属检索漏召下的合理拒答。 |
| RunB rerank | q-0089 | single_hop | 5 / 5.0 | [1] | supported | [1]原文“In all of our attacks, we use a 3x3 checkerboard trigger...bottom left corner”逐字支撑 3x3 棋盘格与左下角；Rerank 解决了跨论文触发器混杂导致的歧义。 |
| RunB rerank | q-0091 | single_hop | 5 / 5.0 | [1] | supported | 复核完整 483 字符引用块（非截断预览），末尾完整为“WavLM, HuBERT, wav2vec 2.0, and Whisper.”，四个编码器名全部有原文支撑，judge faith=5.0 正确。 |
| RunB rerank | q-0093 | single_hop | 5 / 5.0 | [1, 3] | supported | [1]chunk 2 开头即为“Virtual Prompt Injection (VPI) as a novel backdoor attack setting tailored for instruction-tuned LLMs”；中文译名“虚拟提示注入”为原文术语直译，无额外事实添加。 |
| RunB rerank | q-0098 | colloquial | 5 / 5.0 | [3, 4] | supported | [3]支撑隐含假设与输入—输出关系，[4]支撑训练早期投毒样本收敛更快的观察；非连续引用[3,4]映射准确。 |
| RunB rerank | q-0041 | out_of_domain | - / - | [] | supported | OOD 烹饪题纯拒答、零引用、未编造任何菜谱步骤，符合防幻觉预期；OOD 按协议不进 judge 打分故 rel/faith 为空。 |
| RunA hybrid | q-0025 | colloquial | 3 / 5.0 | [2, 3] | supported | 答案所述两条事实（RAG 封装为 Agent 工具[2]、多跳评测关注正确性与推理链[3]）在引用块中逐字有据，faith=5 合理；但开头声明未找到直接说明再给周边资料（半拒答），judge rel=3 准确反映未正面回应问题。 |
| RunA hybrid | q-0060 | colloquial | 3 / 5.0 | [1] | supported | 唯一事实主张“现有防御无法有效防御 BadMerging”在[1]首句逐字有据；模型未编造原因并声明未找到原因说明，faith=5、rel=3 区分合理。 |
| RunA hybrid | q-0062 | colloquial | 4 / 5.0 | [1, 2] | supported | [1]支撑“带触发器时该类任意样本激活后门（跨 sub-type）”，[2]支撑 VCB=vertical class backdoor；备注：原文括号内指后门类型（source-class-agnostic/specific backdoor）而非样本子类，答案措辞略压缩但不构成事实错误，rel=4 公允。 |
| RunA hybrid | q-0022 | single_hop | 5 / 5.0 | [1] | supported | MRR 定义三要点（首个命中名次倒数取均值、衡量位置靠不靠前）在[1]逐字有据，[1]引用合法。 |
| RunA hybrid | q-0047 | single_hop | 5 / 5.0 | [3] | supported | 模型真实上下文引用只有[3]，指向 chunk 52 原文完全支撑“引入监管者共同托管模型”。原始 Run A 记录把题干复述的“文献[67]”中的[67]误判为越界引用（cited=[67,3], valid=False），属 parse_cited_ids 正则 bug；修复排除“文献/论文[N]”后离线重算为 cited=[3]、valid=True。此处判定针对模型真实行为。 |
