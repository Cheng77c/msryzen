"use client";

import React, { useEffect, useState } from "react";
import { toast } from "sonner";

import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { useToolSetupT } from "@/i18n/tool-setup";
import type { AcademicProfile } from "@/lib/tool-registry/setup";
import { describeSetupError } from "./tool-setup-helpers";

type AcademicProfileDialogProps = {
  open: boolean;
  initialProfile: AcademicProfile | null;
  onClose: () => void;
  onSave: (profile: AcademicProfile) => Promise<AcademicProfile>;
};

const EMPTY_PROFILE: AcademicProfile = {
  first_name: "",
  last_name: "",
  email: "",
  institution: "",
};

export function AcademicProfileDialog({
  open,
  initialProfile,
  onClose,
  onSave,
}: AcademicProfileDialogProps) {
  const t = useToolSetupT();
  const [form, setForm] = useState<AcademicProfile>(initialProfile ?? EMPTY_PROFILE);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (open) {
      setForm(initialProfile ?? EMPTY_PROFILE);
      setError(null);
    }
  }, [open, initialProfile]);

  const canSave =
    !saving &&
    form.first_name.trim().length > 0 &&
    form.last_name.trim().length > 0 &&
    form.email.trim().length > 0 &&
    form.institution.trim().length > 0;

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!canSave) return;
    setSaving(true);
    setError(null);
    try {
      await onSave({
        first_name: form.first_name.trim(),
        last_name: form.last_name.trim(),
        email: form.email.trim(),
        institution: form.institution.trim(),
      });
      toast.success(t("setup.profile.saved"));
      onClose();
    } catch (err) {
      setError(describeSetupError(err, t).message);
    } finally {
      setSaving(false);
    }
  };

  const updateField = (field: keyof AcademicProfile, value: string) => {
    setForm((prev) => ({ ...prev, [field]: value }));
  };

  return (
    <Dialog open={open} onOpenChange={(next) => { if (!next && !saving) onClose(); }}>
      <DialogContent className="h-fit w-[min(32rem,94vw)] gap-3 p-5" data-testid="academic-profile-dialog">
        <DialogTitle>{t("setup.profile.title")}</DialogTitle>
        <DialogDescription className="text-[13px] text-fg-muted">
          {t("setup.profile.desc")}
        </DialogDescription>
        <form onSubmit={(e) => void handleSubmit(e)} className="flex flex-col gap-3">
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <label className="flex flex-col gap-1 text-[13px]">
              <span>{t("setup.restricted.nesvilab.firstName")}</span>
              <Input
                data-testid="profile-first-name"
                value={form.first_name}
                disabled={saving}
                onChange={(e) => updateField("first_name", e.target.value)}
                className="h-8 bg-background text-[13px]"
              />
            </label>
            <label className="flex flex-col gap-1 text-[13px]">
              <span>{t("setup.restricted.nesvilab.lastName")}</span>
              <Input
                data-testid="profile-last-name"
                value={form.last_name}
                disabled={saving}
                onChange={(e) => updateField("last_name", e.target.value)}
                className="h-8 bg-background text-[13px]"
              />
            </label>
          </div>
          <label className="flex flex-col gap-1 text-[13px]">
            <span>{t("setup.restricted.nesvilab.email")}</span>
            <Input
              type="email"
              data-testid="profile-email"
              value={form.email}
              disabled={saving}
              onChange={(e) => updateField("email", e.target.value)}
              className="h-8 bg-background text-[13px]"
            />
          </label>
          <label className="flex flex-col gap-1 text-[13px]">
            <span>{t("setup.restricted.nesvilab.institution")}</span>
            <Input
              data-testid="profile-institution"
              value={form.institution}
              disabled={saving}
              onChange={(e) => updateField("institution", e.target.value)}
              className="h-8 bg-background text-[13px]"
            />
          </label>
          {error && (
            <div role="alert" data-testid="academic-profile-error" className="text-[13px] text-destructive">
              {error}
            </div>
          )}
          <div className="flex justify-end gap-2 pt-1">
            <Button type="button" variant="outline" size="sm" disabled={saving} onClick={onClose}>
              {t("setup.profile.cancel")}
            </Button>
            <Button type="submit" size="sm" disabled={!canSave} data-testid="profile-save">
              {saving ? t("setup.profile.saving") : t("setup.profile.save")}
            </Button>
          </div>
        </form>
      </DialogContent>
    </Dialog>
  );
}
