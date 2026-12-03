# 流程模板

模板清单以 `find_tools(op='templates')` 的返回为准，本文不抄清单，只写怎样用。

## 载入

- `edit_workflow(ops=[{op:'load_template', template_id: …}])` 用模板整份替换当前工作 tab：不新开 tab，标题取模板名，步骤、参数、连线与输入绑定原样带上。
- 载入后各步的 `step_id` 以返回的 steps 为准，不按工具名猜。
- 清单里有与所求流程相符的模板时，先载入，再用 `set_params` 或 `clone_tab` 调整；不要用 `add_step` 一步步手搭同一条链。
- 搜库步骤报蛋白库没有诱饵时，可以载入自带诱饵库的 `fp-*` 模板；也可以在原流程里加建库步骤并接到搜库步骤。这类报错先自己修了再重跑。

## 对比参数组

- 源 tab 原样作基线，每个变体用 `clone_tab` 各复制一个 tab，只改要对比的参数，各带完整下游。
- 只想改下游的筛选、阈值或打分时，源 tab 里要有独立的下游步骤，复制时 `share_upstream_of` 填该下游步骤，上游固定到源 tab 最近一次完成的运行、不重跑。
- 之后用 `run_workflow` 的 `tab_ids` 一起运行，结果按 tab 标题对应。

## 保存

- `{op:'save_template', template_id, label?, description?, overwrite?, parametrize?}` 把当前 tab 存成模板：默认把文件路径类参数置空成占位槽，调过的其他参数留作模板默认值；`parametrize=false` 原样保存。
