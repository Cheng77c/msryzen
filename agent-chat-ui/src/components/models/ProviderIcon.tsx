import { Server } from "lucide-react";
import { cn } from "@/lib/utils";

/** 厂商图标（@lobehub/icons-static-svg，见 public/provider-icons/LICENSE）；自定义厂商用通用图标。 */
export function ProviderIcon({
  icon,
  className,
}: {
  icon: string;
  className?: string;
}) {
  return icon ? (
    <img
      src={`/provider-icons/${icon}.svg`}
      alt=""
      aria-hidden
      className={cn("size-5 shrink-0", className)}
    />
  ) : (
    <Server
      aria-hidden
      className={cn("size-5 shrink-0 text-fg-subtle", className)}
    />
  );
}
