import * as React from "react";
import { cva, type VariantProps } from "class-variance-authority";
import { cn } from "@/lib/utils";

const badgeVariants = cva(
  "inline-flex items-center rounded-md border px-2 py-0.5 text-[11px] font-medium",
  {
    variants: {
      variant: {
        default: "border-border bg-muted text-muted-foreground",
        healthy: "border-healthy/25 bg-healthy/10 text-healthy",
        warning: "border-warning/25 bg-warning/10 text-warning",
        critical: "border-critical/25 bg-critical/10 text-critical",
        info: "border-info/25 bg-info/10 text-info",
        running: "border-info/30 bg-info/10 text-info animate-pulse-subtle",
        selected: "border-accent/30 bg-accent/10 text-accent",
        cloud: "border-info/25 bg-info/10 text-info",
        edge: "border-border bg-muted text-foreground",
      },
    },
    defaultVariants: { variant: "default" },
  },
);

export interface BadgeProps
  extends React.HTMLAttributes<HTMLDivElement>,
    VariantProps<typeof badgeVariants> {}

function Badge({ className, variant, ...props }: BadgeProps) {
  return <div className={cn(badgeVariants({ variant }), className)} {...props} />;
}

export { Badge, badgeVariants };
