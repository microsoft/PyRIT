import { Button, makeStyles } from '@fluentui/react-components'
import { FolderOpenRegular } from '@fluentui/react-icons'

import { mobileTouchTarget } from '@/styles/touchTargets'

const useStyles = makeStyles({ root: { ...mobileTouchTarget, alignSelf: 'flex-start' } })

/** Opens the Datasets page in a new tab, so unsaved form edits stay. */
export default function BrowseDatasetsButton() {
  const styles = useStyles()
  return (
    <Button as="a" href="/datasets" target="_blank" rel="noopener noreferrer" role="link" appearance="secondary"
      className={styles.root} icon={<FolderOpenRegular />}>
      Browse datasets
    </Button>
  )
}
