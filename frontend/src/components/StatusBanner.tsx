import type { ReactElement } from 'react'

import { Button, Text } from '@fluentui/react-components'

interface StatusBannerProps {
  icon: ReactElement
  text: string
  buttonText?: string
  buttonIcon?: ReactElement
  onButtonClick?: (() => void) | undefined
  testId: string
  className: string
  textClassName: string
  buttonTestId?: string
  buttonClassName?: string
}

/** A banner in place of a message box, saying why it can't be used, with an optional way forward. */
export default function StatusBanner({
  icon, text, buttonText, buttonIcon, onButtonClick, testId, className, textClassName, buttonTestId, buttonClassName,
}: StatusBannerProps) {
  return (
    <div className={className} data-testid={testId}>
      {icon}
      <Text className={textClassName} size={300}>{text}</Text>
      {onButtonClick && buttonText && (
        <Button className={buttonClassName} appearance="primary"
          {...(buttonIcon ? { icon: buttonIcon } : {})}
          onClick={onButtonClick} data-testid={buttonTestId}>{buttonText}</Button>
      )}
    </div>
  )
}
