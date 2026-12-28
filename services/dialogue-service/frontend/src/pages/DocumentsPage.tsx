import { DocumentsWorkspace } from '@/components/DocumentsWorkspace'
import { PageHeader, StatusBadge, WorkflowRail } from '@/components/shared'
import type { DocgenResult } from '@/types/api'

export function DocumentsPage(props: {
  docgenResult: DocgenResult | null
  docgenContext: Record<string, unknown> | null
  authToken?: string | null
}) {
  return (
    <div className="space-y-5">
      <PageHeader
        aside={<StatusBadge tone="accent">Artefact genere</StatusBadge>}
        description="Revue documentaire, contexte et telechargement simple. Le document est traite comme un artefact produit, pas comme un message de chat."
        eyebrow="Documents"
        highlights={[
          { label: 'Nature', value: 'Artefact produit' },
          { label: 'Usage', value: 'Lecture, revue, export' },
          { label: 'Trace', value: 'Contexte conserve' },
        ]}
        signal="Le document final, son contexte et sa restitution restent separes du pilotage conversationnel."
        title="Workspace documentaire"
      />
      <WorkflowRail
        caption="La fabrication d'un document suit son propre couloir: contexte, generation, revue puis export."
        steps={[
          {
            label: 'Contexte',
            caption: 'Assembler les donnees offre et contrepartie',
            state: props.docgenContext ? 'done' : 'active',
          },
          {
            label: 'Generation',
            caption: 'Appeler le backend documentaire',
            state: props.docgenResult
              ? 'done'
              : props.docgenContext
                ? 'active'
                : 'upcoming',
          },
          {
            label: 'Revue',
            caption: 'Lire le draft hors transcript',
            state: props.docgenResult ? 'active' : 'upcoming',
          },
          {
            label: 'Export',
            caption: 'Telecharger ou publier plus tard',
            state: props.docgenResult ? 'done' : 'upcoming',
          },
        ]}
        title="Couloir documentaire"
      />
      <DocumentsWorkspace
        authToken={props.authToken}
        context={props.docgenContext}
        result={props.docgenResult}
      />
    </div>
  )
}
