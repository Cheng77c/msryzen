import { describe, expect, it } from "vitest";
import { modelsEn, modelsZh } from "./models";

describe("model settings i18n", () => {
  it("has the same keys in zh and en, none empty", () => {
    expect(Object.keys(modelsEn).sort()).toEqual(Object.keys(modelsZh).sort());
    for (const dict of [modelsZh, modelsEn])
      for (const value of Object.values(dict))
        expect(value.trim()).not.toBe("");
  });
  it("keeps zh copy formal: no second person, no colloquial particles", () => {
    for (const value of Object.values(modelsZh))
      expect(value).not.toMatch(/[你您吧呢啦嘛]/);
  });
  it("contains exact first-run guidance and status copy in zh and en", () => {
    expect(modelsZh.firstRunTitle).toBe("请先配置模型服务");
    expect(modelsEn.firstRunTitle).toBe("Configure a model service first");
    expect(modelsZh.firstRunDesc).toBe(
      "MSRyzen 不内置模型密钥。请选择服务商预设，或填写接口地址与 API 密钥；保存主模型后即可开始使用。",
    );
    expect(modelsEn.firstRunDesc).toBe(
      "MSRyzen ships without model keys. Choose a provider preset or enter an endpoint and API key; MSRyzen is ready once the main model is saved.",
    );
    expect(modelsZh.statusInvalid).toBe(
      "当前模型配置有误，请核对主模型与辅助模型设置后重新保存。",
    );
    expect(modelsEn.statusInvalid).toBe(
      "The model configuration is invalid. Check the main and auxiliary model settings and save again.",
    );
    expect(modelsZh.statusMissingSecret).toBe(
      "已配置的模型密钥无法读取，请重新填写密钥或检查环境变量。",
    );
    expect(modelsEn.statusMissingSecret).toBe(
      "The configured model key cannot be read. Enter the key again or check the environment variable.",
    );
    expect(modelsZh.composerUnusableNotice).toBe(
      '尚未配置可用模型。请在“设置 → 模型”中完成配置后再发送消息。',
    );
    expect(modelsEn.composerUnusableNotice).toBe(
      "No usable model is configured. Complete the setup under Settings → Models before sending a message.",
    );
  });
});
