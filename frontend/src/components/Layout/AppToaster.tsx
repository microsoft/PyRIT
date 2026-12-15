import { Toaster } from '@fluentui/react-components'

import { APP_TOASTER_ID } from '@/hooks/useAppToast'

/** The app's one toaster; pages show toasts in it with `useAppToast`. */
export default function AppToaster() {
  return <Toaster toasterId={APP_TOASTER_ID} position="bottom-end" pauseOnHover pauseOnWindowBlur />
}
