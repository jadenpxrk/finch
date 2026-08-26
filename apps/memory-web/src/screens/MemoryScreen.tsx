import { ScreenHeader, ScreenPage, ScreenState } from "@base-design-system/react/screen-layout";

export function MemoryScreen() {
  return (
    <ScreenPage width="narrow">
      <ScreenHeader
        eyebrow="Inspector"
        title="Memory"
        description="What I know about you."
      />
      <ScreenState
        title="Inspector is next"
        description="Belief cards, one-tap fix, and forget will live here."
      />
    </ScreenPage>
  );
}
