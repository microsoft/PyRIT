import { expect, type Locator } from '@playwright/test'

/**
 * Waits for a Fluent AccordionPanel's open motion to finish.
 *
 * The panel animates its height inside overflow: hidden, so a pointer action that starts before the
 * motion ends can be released over a different element and the click never reaches its target. Wait on
 * the panel's own animations, not its subtree's, because a spinner inside it may animate forever.
 */
export async function waitForPanelMotion(panel: Locator): Promise<void> {
  await panel.evaluate(async (element: Element): Promise<void> => {
    await Promise.all(element.getAnimations().map((animation: Animation): Promise<Animation> => animation.finished))
  })
}

/** Opens an accordion with a pointer click and waits until its panel is still and ready for clicks. */
export async function openAccordion(toggle: Locator, panel: Locator): Promise<void> {
  await toggle.click()
  await expect(toggle).toHaveAttribute('aria-expanded', 'true')
  await waitForPanelMotion(panel)
}
