import { useCallback, useEffect, useMemo, useState, type ReactNode } from 'react'
import { useParams } from 'react-router-dom'
import {
  BadgeCheck,
  Building2,
  CalendarDays,
  Globe,
  Layers,
  Mail,
  MapPin,
  Network,
  Pencil,
  Phone,
  Users,
} from 'lucide-react'
import { toast } from 'sonner'

import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Textarea } from '@/components/ui/textarea'
import {
  EmptyState,
  InitialsAvatar,
  ProfileField,
  SectionCard,
  SignalChip,
} from '@/components/shared'
import { cn } from '@/lib/utils'
import { FastApiClient } from '@/lib/api'
import type {
  EnterpriseProfile,
  EnterpriseProfileUpdate,
} from '@/types/api'

function valueOrDash(value: unknown): string {
  if (value === null || value === undefined || value === '') return '-'
  return String(value)
}

function normalizeUrl(value: string): string {
  return /^https?:\/\//i.test(value) ? value : `https://${value}`
}

export function EnterprisePage(props: { authToken: string | null; self?: boolean }) {
  const client = useMemo(() => new FastApiClient(), [])
  const params = useParams()
  const enterpriseId = props.self ? null : params.enterpriseId ?? null
  const [profile, setProfile] = useState<EnterpriseProfile | null>(null)
  const [pending, setPending] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [editing, setEditing] = useState(false)

  const load = useCallback(async () => {
    if (!props.authToken) return
    setPending(true)
    setError(null)
    try {
      const data = props.self
        ? await client.getMyEnterprise(props.authToken)
        : await client.getEnterprise(String(enterpriseId), props.authToken)
      setProfile(data)
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : 'Profil introuvable.')
    } finally {
      setPending(false)
    }
  }, [client, enterpriseId, props.authToken, props.self])

  useEffect(() => {
    void load()
  }, [load])

  if (pending) {
    return <p className="text-muted-foreground p-4 text-sm">Chargement du profil...</p>
  }
  if (error || !profile) {
    return (
      <EmptyState
        icon={<Building2 className="size-6" />}
        title="Profil indisponible"
        body={error ?? 'Cette entreprise est introuvable.'}
      />
    )
  }

  const locationLine = [
    profile.region || profile.location,
    profile.country,
  ]
    .filter(Boolean)
    .join(', ')
  const subtitleParts = [profile.legal_form, profile.sector, locationLine].filter(
    Boolean,
  )
  const revenue = profile.annual_revenue_text || profile.annual_revenue_amount

  return (
    <div className="space-y-5">
      {/* Company hero */}
      <header className="border-border bg-card relative overflow-hidden rounded-2xl border p-6 sm:p-8">
        <div className="flex flex-col gap-6 sm:flex-row sm:items-start sm:justify-between">
          <div className="flex min-w-0 items-start gap-4 sm:gap-5">
            <InitialsAvatar name={profile.display_name} size="lg" />
            <div className="min-w-0">
              <span className="text-muted-foreground text-xs font-semibold tracking-[0.16em] uppercase">
                {profile.is_owner ? 'Mon entreprise' : 'Profil entreprise'}
              </span>
              <h1 className="mt-1.5 text-2xl font-semibold tracking-tight text-balance sm:text-[1.75rem]">
                {profile.display_name || 'Entreprise'}
              </h1>
              {subtitleParts.length ? (
                <p className="text-muted-foreground mt-1.5 text-sm sm:text-[0.95rem]">
                  {subtitleParts.join(' · ')}
                </p>
              ) : null}
              <div className="mt-3 flex flex-wrap gap-2">
                {profile.sector ? (
                  <SignalChip tone="accent" icon={<Layers />} label={profile.sector} />
                ) : null}
                {profile.size_category ? (
                  <SignalChip icon={<Users />} label={profile.size_category} />
                ) : null}
                {locationLine ? (
                  <SignalChip icon={<MapPin />} label={locationLine} />
                ) : null}
                {profile.certifications.slice(0, 1).map((cert) => (
                  <SignalChip
                    key={cert}
                    tone="success"
                    icon={<BadgeCheck />}
                    label={cert}
                  />
                ))}
              </div>
            </div>
          </div>

          <div className="flex shrink-0 items-center gap-5 sm:flex-col sm:items-end">
            <CompletenessRing
              score={profile.completeness.score}
              level={profile.completeness.level}
            />
            {profile.is_owner ? (
              <Button size="sm" variant="outline" onClick={() => setEditing((v) => !v)}>
                <Pencil className="size-4" />
                {editing ? 'Fermer' : 'Completer le profil'}
              </Button>
            ) : null}
          </div>
        </div>

        {/* Quick facts */}
        <div className="border-border mt-6 grid grid-cols-2 gap-x-6 gap-y-5 border-t pt-6 sm:grid-cols-3 lg:grid-cols-5">
          <Fact
            icon={<Users />}
            label="Effectif"
            value={valueOrDash(profile.employee_count)}
          />
          <Fact
            icon={<Layers />}
            label="Chiffre d'affaires"
            value={valueOrDash(revenue)}
          />
          <Fact
            icon={<CalendarDays />}
            label="Creation"
            value={valueOrDash(profile.year_founded)}
          />
          <Fact
            icon={<Network />}
            label="Relations"
            value={profile.relationships.length || '-'}
          />
          <Fact
            icon={<BadgeCheck />}
            label="Offres publiees"
            value={profile.published_offers.length || '-'}
          />
        </div>
      </header>

      {profile.is_owner && editing ? (
        <ProfileEditor
          profile={profile}
          authToken={props.authToken}
          onSaved={(updated) => {
            setProfile(updated)
            setEditing(false)
          }}
        />
      ) : null}

      {profile.activity_description ? (
        <SectionCard title="Apercu" subtitle="Activite declaree par l'entreprise.">
          <p className="text-sm leading-relaxed text-pretty">
            {profile.activity_description}
          </p>
        </SectionCard>
      ) : null}

      <div className="grid gap-5 lg:grid-cols-2">
        <SectionCard title="Identite juridique" subtitle="Informations legales declarees.">
          <dl className="grid gap-4 sm:grid-cols-2">
            <ProfileField label="Raison sociale" value={valueOrDash(profile.display_name)} />
            <ProfileField label="Forme juridique" value={valueOrDash(profile.legal_form)} />
            <ProfileField label="RC / ICE" value={valueOrDash(profile.registration_number)} />
            <ProfileField label="Representant" value={valueOrDash(profile.representative_name)} />
            <ProfileField label="Annee de creation" value={valueOrDash(profile.year_founded)} />
            <ProfileField label="Source du profil" value={valueOrDash(profile.role)} />
          </dl>
        </SectionCard>

        <SectionCard title="Activite et presence" subtitle="Secteur, implantation et couverture.">
          <dl className="grid gap-4 sm:grid-cols-2">
            <ProfileField label="Secteur" value={valueOrDash(profile.sector)} />
            <ProfileField label="Pays" value={valueOrDash(profile.country)} />
            <ProfileField
              label="Ville / region"
              value={valueOrDash(profile.region || profile.location)}
            />
            <ProfileField label="Categorie de taille" value={valueOrDash(profile.size_category)} />
          </dl>
          <div className="mt-5 space-y-4">
            <ChipCluster label="Zones couvertes" items={profile.zones} variant="secondary" />
            <ChipCluster label="Codes NACE" items={profile.nace_codes} variant="muted" />
          </div>
        </SectionCard>

        <SectionCard title="Capacite et certifications" subtitle="Taille, revenu et conformite.">
          <dl className="grid gap-4 sm:grid-cols-2">
            <ProfileField label="Effectif" value={valueOrDash(profile.employee_count)} />
            <ProfileField label="Chiffre d'affaires" value={valueOrDash(revenue)} />
          </dl>
          <div className="mt-5">
            <ChipCluster
              label="Certifications"
              items={profile.certifications}
              variant="secondary"
              icon={<BadgeCheck className="size-3" />}
              emptyLabel="Aucune certification declaree."
            />
          </div>
        </SectionCard>

        <SectionCard title="Contact et liens" subtitle="Coordonnees publiques de l'entreprise.">
          <dl className="space-y-4">
            <ProfileField
              label="Site web"
              value={
                profile.website ? (
                  <a
                    href={normalizeUrl(profile.website)}
                    target="_blank"
                    rel="noreferrer"
                    className="text-primary inline-flex items-center gap-1.5 hover:underline"
                  >
                    <Globe className="size-3.5" />
                    {profile.website}
                  </a>
                ) : (
                  '-'
                )
              }
            />
            <ProfileField
              label="Email"
              value={
                profile.email_contact ? (
                  <span className="inline-flex items-center gap-1.5">
                    <Mail className="text-muted-foreground size-3.5" />
                    {profile.email_contact}
                  </span>
                ) : (
                  '-'
                )
              }
            />
            <ProfileField
              label="Telephone"
              value={
                profile.phone ? (
                  <span className="inline-flex items-center gap-1.5">
                    <Phone className="text-muted-foreground size-3.5" />
                    {profile.phone}
                  </span>
                ) : (
                  '-'
                )
              }
            />
          </dl>
        </SectionCard>
      </div>

      <SectionCard
        title="Positionnement et partenariats"
        subtitle="Types de partenariats recherches et signaux metier."
      >
        <div className="space-y-4">
          <ChipCluster
            label="Types de partenariat"
            items={profile.partnership_types}
            variant="outline"
            emptyLabel="Aucun type de partenariat declare."
          />
          <ChipCluster label="Mots-cles" items={profile.user_keywords} variant="muted" />
          {profile.derived_keywords.length ? (
            <ChipCluster
              label="Signaux derives"
              items={profile.derived_keywords.slice(0, 16)}
              variant="muted"
            />
          ) : null}
        </div>
      </SectionCard>

      <div className="grid gap-5 lg:grid-cols-2">
        <SectionCard
          title="Reseau de partenariats"
          subtitle="Liens declares vers d'autres entreprises (base pour le futur GNN)."
        >
          {profile.relationships.length === 0 ? (
            <EmptyState
              icon={<Network className="size-6" />}
              title="Aucune relation"
              body="Aucun lien de partenariat n'est encore enregistre pour cette entreprise."
            />
          ) : (
            <div className="flex flex-wrap gap-2">
              {profile.relationships.slice(0, 24).map((rel) => (
                <Badge key={rel.relationship_id} variant="outline">
                  <Network className="size-3" />
                  {rel.relationship_type}
                </Badge>
              ))}
            </div>
          )}
        </SectionCard>

        <SectionCard
          title="Offres publiees"
          subtitle="Appels a partenariat ouverts par cette entreprise."
        >
          {profile.published_offers.length === 0 ? (
            <EmptyState
              icon={<Layers className="size-6" />}
              title="Aucune offre publiee"
              body="Cette entreprise n'a pas encore publie d'offre sur la plateforme."
            />
          ) : (
            <div className="space-y-3">
              {profile.published_offers.map((offer) => (
                <div
                  key={offer.offre_id}
                  className="border-border bg-background/40 rounded-xl border p-4"
                >
                  <div className="flex items-start justify-between gap-3">
                    <p className="text-sm font-medium">{offer.title}</p>
                    <Badge variant="success">Publiee</Badge>
                  </div>
                  {offer.summary ? (
                    <p className="text-muted-foreground mt-1.5 line-clamp-2 text-xs leading-relaxed">
                      {offer.summary}
                    </p>
                  ) : null}
                  <div className="mt-3 flex flex-wrap gap-2">
                    {offer.partner_type ? (
                      <SignalChip label={offer.partner_type} />
                    ) : null}
                    {offer.target_zone ? (
                      <SignalChip icon={<MapPin />} label={offer.target_zone} />
                    ) : null}
                    {offer.submission_deadline ? (
                      <SignalChip
                        tone="warning"
                        icon={<CalendarDays />}
                        label={`Echeance ${offer.submission_deadline}`}
                      />
                    ) : null}
                  </div>
                </div>
              ))}
            </div>
          )}
        </SectionCard>
      </div>

      <SectionCard
        title="Completude et provenance"
        subtitle="Fondations de confiance et de verification (base evolutive)."
      >
        <dl className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <ProfileField
            label="Completude"
            value={`${profile.completeness.score}% · ${profile.completeness.level}`}
          />
          <ProfileField label="Source" value={valueOrDash(profile.role)} />
          <ProfileField label="Verification" value="Non verifie (a venir)" />
          <ProfileField label="Derniere mise a jour" value={valueOrDash(profile.updated_at)} />
        </dl>
        {profile.completeness.missing.length ? (
          <div className="border-border bg-background/40 mt-5 rounded-xl border p-4">
            <p className="text-muted-foreground text-xs font-medium tracking-wide uppercase">
              A completer pour renforcer le profil
            </p>
            <div className="mt-2.5 flex flex-wrap gap-1.5">
              {profile.completeness.missing.slice(0, 10).map((item) => (
                <Badge key={item} variant="muted">
                  {item}
                </Badge>
              ))}
            </div>
          </div>
        ) : null}
      </SectionCard>
    </div>
  )
}

function CompletenessRing(props: {
  score: number
  level: 'complete' | 'partial' | 'incomplete'
}) {
  const radius = 26
  const circumference = 2 * Math.PI * radius
  const offset = circumference * (1 - Math.min(Math.max(props.score, 0), 100) / 100)
  const colorClass =
    props.level === 'complete'
      ? 'text-success'
      : props.level === 'partial'
        ? 'text-warning'
        : 'text-muted-foreground'
  const levelLabel =
    props.level === 'complete'
      ? 'Profil complet'
      : props.level === 'partial'
        ? 'Profil partiel'
        : 'A completer'
  return (
    <div className="flex items-center gap-3">
      <div className="relative size-[68px] shrink-0">
        <svg viewBox="0 0 64 64" className="size-full -rotate-90">
          <circle
            cx="32"
            cy="32"
            r={radius}
            fill="none"
            strokeWidth="6"
            className="stroke-muted"
          />
          <circle
            cx="32"
            cy="32"
            r={radius}
            fill="none"
            stroke="currentColor"
            strokeWidth="6"
            strokeLinecap="round"
            strokeDasharray={circumference}
            strokeDashoffset={offset}
            className={cn('transition-[stroke-dashoffset]', colorClass)}
          />
        </svg>
        <div className="absolute inset-0 flex items-center justify-center">
          <span className="text-sm font-semibold tabular-nums">{props.score}%</span>
        </div>
      </div>
      <span className={cn('text-xs font-medium sm:hidden', colorClass)}>{levelLabel}</span>
      <span className="text-muted-foreground hidden text-[0.7rem] font-medium tracking-wide uppercase sm:block">
        {levelLabel}
      </span>
    </div>
  )
}

function Fact(props: { icon: ReactNode; label: string; value: ReactNode }) {
  return (
    <div className="flex items-start gap-2.5">
      <span className="text-muted-foreground mt-0.5 [&_svg]:size-4">{props.icon}</span>
      <div className="min-w-0">
        <p className="text-muted-foreground text-[0.7rem] font-medium tracking-wide uppercase">
          {props.label}
        </p>
        <p className="mt-0.5 text-sm font-semibold tabular-nums">{props.value}</p>
      </div>
    </div>
  )
}

function ChipCluster(props: {
  label: string
  items: string[]
  variant: 'secondary' | 'outline' | 'muted'
  icon?: ReactNode
  emptyLabel?: string
}) {
  return (
    <div className="space-y-1.5">
      <p className="text-muted-foreground text-[0.7rem] font-medium tracking-wide uppercase">
        {props.label}
      </p>
      {props.items.length ? (
        <div className="flex flex-wrap gap-1.5">
          {props.items.map((item) => (
            <Badge key={item} variant={props.variant}>
              {props.icon}
              {item}
            </Badge>
          ))}
        </div>
      ) : (
        <p className="text-muted-foreground text-xs">
          {props.emptyLabel ?? 'Non renseigne.'}
        </p>
      )}
    </div>
  )
}

function ProfileEditor(props: {
  profile: EnterpriseProfile
  authToken: string | null
  onSaved: (updated: EnterpriseProfile) => void
}) {
  const client = useMemo(() => new FastApiClient(), [])
  const [form, setForm] = useState({
    legal_form: props.profile.legal_form ?? '',
    registration_number: props.profile.registration_number ?? '',
    representative_name: props.profile.representative_name ?? '',
    website: props.profile.website ?? '',
    phone: props.profile.phone ?? '',
    email_contact: props.profile.email_contact ?? '',
    year_founded: props.profile.year_founded?.toString() ?? '',
    employee_count: props.profile.employee_count?.toString() ?? '',
    annual_revenue_text: props.profile.annual_revenue_text ?? '',
    activity_description: props.profile.activity_description ?? '',
    certifications: props.profile.certifications.join(', '),
    zones: props.profile.zones.join(', '),
    nace_codes: props.profile.nace_codes.join(', '),
    partnership_types: props.profile.partnership_types.join(', '),
    user_keywords: props.profile.user_keywords.join(', '),
  })
  const [saving, setSaving] = useState(false)

  const splitList = (value: string) =>
    value
      .split(',')
      .map((item) => item.trim())
      .filter(Boolean)

  const handleSave = async () => {
    if (!props.authToken) return
    setSaving(true)
    const payload: EnterpriseProfileUpdate = {
      legal_form: form.legal_form.trim() || undefined,
      registration_number: form.registration_number.trim() || undefined,
      representative_name: form.representative_name.trim() || undefined,
      website: form.website.trim() || undefined,
      phone: form.phone.trim() || undefined,
      email_contact: form.email_contact.trim() || undefined,
      year_founded: form.year_founded.trim() ? Number(form.year_founded) : undefined,
      employee_count: form.employee_count.trim() ? Number(form.employee_count) : undefined,
      annual_revenue_text: form.annual_revenue_text.trim() || undefined,
      activity_description: form.activity_description.trim() || undefined,
      certifications: splitList(form.certifications),
      zones: splitList(form.zones),
      nace_codes: splitList(form.nace_codes),
      partnership_types: splitList(form.partnership_types),
      user_keywords: splitList(form.user_keywords),
    }
    try {
      const updated = await client.updateMyEnterprise(payload, props.authToken)
      toast.success('Profil mis a jour', {
        description: `Completude ${updated.completeness.score}%.`,
      })
      props.onSaved(updated)
    } catch (caught) {
      toast.error('Mise a jour impossible', {
        description: caught instanceof Error ? caught.message : 'Reessayez.',
      })
    } finally {
      setSaving(false)
    }
  }

  const field = (key: keyof typeof form) => (event: { target: { value: string } }) =>
    setForm((prev) => ({ ...prev, [key]: event.target.value }))

  return (
    <SectionCard
      title="Completer le profil entreprise"
      subtitle="Des informations completes debloquent des actions plus avancees sur la plateforme."
      tone="accent"
    >
      <div className="grid gap-3 md:grid-cols-2">
        <Labeled label="Forme juridique"><Input value={form.legal_form} onChange={field('legal_form')} placeholder="SARL" /></Labeled>
        <Labeled label="RC / ICE"><Input value={form.registration_number} onChange={field('registration_number')} /></Labeled>
        <Labeled label="Representant"><Input value={form.representative_name} onChange={field('representative_name')} placeholder="Nom du representant" /></Labeled>
        <Labeled label="Site web"><Input value={form.website} onChange={field('website')} /></Labeled>
        <Labeled label="Telephone"><Input value={form.phone} onChange={field('phone')} /></Labeled>
        <Labeled label="Email de contact"><Input value={form.email_contact} onChange={field('email_contact')} /></Labeled>
        <Labeled label="Annee de creation"><Input value={form.year_founded} onChange={field('year_founded')} inputMode="numeric" placeholder="2021" /></Labeled>
        <Labeled label="Effectif"><Input value={form.employee_count} onChange={field('employee_count')} inputMode="numeric" /></Labeled>
        <Labeled label="Chiffre d'affaires"><Input value={form.annual_revenue_text} onChange={field('annual_revenue_text')} placeholder="12 000 000 MAD" /></Labeled>
        <Labeled label="Certifications (virgules)"><Input value={form.certifications} onChange={field('certifications')} placeholder="ISO 9001, HACCP" /></Labeled>
        <Labeled label="Zones (virgules)"><Input value={form.zones} onChange={field('zones')} placeholder="Casablanca, Rabat" /></Labeled>
        <Labeled label="Codes NACE (virgules)"><Input value={form.nace_codes} onChange={field('nace_codes')} placeholder="46.39" /></Labeled>
        <Labeled label="Types de partenariat (virgules)"><Input value={form.partnership_types} onChange={field('partnership_types')} placeholder="distributeur, sous-traitant" /></Labeled>
      </div>
      <div className="mt-3 space-y-1.5">
        <Label>Description de l'activite</Label>
        <Textarea value={form.activity_description} onChange={field('activity_description')} rows={3} />
      </div>
      <div className="mt-3 space-y-1.5">
        <Label>Mots-cles (virgules)</Label>
        <Input value={form.user_keywords} onChange={field('user_keywords')} placeholder="logistique, transport, supply chain" />
      </div>
      <div className="mt-4 flex justify-end">
        <Button disabled={saving} onClick={() => void handleSave()}>
          {saving ? 'Enregistrement...' : 'Enregistrer le profil'}
        </Button>
      </div>
    </SectionCard>
  )
}

function Labeled(props: { label: string; children: ReactNode }) {
  return (
    <div className="space-y-1.5">
      <Label>{props.label}</Label>
      {props.children}
    </div>
  )
}
