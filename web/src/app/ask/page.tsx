import { Suspense } from "react";

import { AskWorkspace } from "@/components/ask-workspace";

export default function AskPage() {
  return (
    <Suspense
      fallback={
        <div className="mx-auto max-w-[1440px] px-4 py-8 text-sm text-slate-500 sm:px-6">
          Loading analyst workspace…
        </div>
      }
    >
      <AskWorkspace />
    </Suspense>
  );
}
