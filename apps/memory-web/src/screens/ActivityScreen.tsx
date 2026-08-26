import { ScreenHeader, ScreenPage, ScreenState } from "@base-design-system/react/screen-layout";

export function ActivityScreen() {
  return (
    <ScreenPage width="narrow">
      <ScreenHeader
        eyebrow="Ingestion"
        title="Activity"
        description="What memory is learning as sources arrive."
      />
      <ScreenState
        title="Activity feed is next"
        description="Learned and discarded lines will show up here."
      />
    </ScreenPage>
  );
}
