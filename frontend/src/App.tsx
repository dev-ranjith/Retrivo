
import { useEffect, useState } from 'react'
import type { FormEvent, ReactNode } from 'react'
import type { Session } from '@supabase/supabase-js'
import {
  ShieldCheck,
  ArrowRight,
  Plus,
  LogOut,
  Upload,
  FileText,
  CheckCircle2,
  Clock,
  Sparkles,
  RefreshCw,
  Trash2,
  ArrowLeft,
  Copy,
  AlertCircle,
  Loader2,
  Globe2,
  LockKeyhole,
  FolderOpen,
} from 'lucide-react'

import {
  supabase,
  signIn,
  signUp,
  signOut,
  resetPassword,
  updatePassword,
} from './supabase'

import { api } from './api'
import type {
  CaseSummary,
  RecoveryCase,
} from './api'

import './App.css'

type Data = Record<string, unknown>
type AuthMode = 'login' | 'signup' | 'reset' | 'password'
type Page = 'home' | 'auth' | 'dashboard' | 'new' | 'case'

function asObject(value: unknown): Data {
  return value && typeof value === 'object'
    ? (value as Data)
    : {}
}

function asList(value: unknown): Data[] {
  return Array.isArray(value)
    ? value.map(asObject)
    : []
}

function text(value: unknown): string {
  return typeof value === 'string'
    ? value
    : typeof value === 'number'
      ? String(value)
      : ''
}

function humanize(value: unknown): string {
  const result = text(value).replace(/_/g, ' ')
  return result
    ? result.charAt(0).toUpperCase() + result.slice(1)
    : 'Unknown'
}

function errorMessage(error: unknown): string {
  return error instanceof Error
    ? error.message
    : 'Something went wrong. Please try again.'
}

function formatDate(value: unknown): string {
  const date = new Date(text(value))

  return Number.isNaN(date.getTime())
    ? 'Date unavailable'
    : date.toLocaleString()
}

function safeUrl(value: unknown): string | null {
  try {
    const url = new URL(text(value))

    return url.protocol === 'https:'
      ? url.href
      : null
  } catch {
    return null
  }
}

function Status({ value }: { value: string }) {
  return (
    <span className={`status status-${value}`}>
      {humanize(value)}
    </span>
  )
}

function Panel({
  title,
  children,
}: {
  title: string
  children: ReactNode
}) {
  return (
    <section className="panel">
      <h2>{title}</h2>
      {children}
    </section>
  )
}

function StringList({ value }: { value: unknown }) {
  if (!Array.isArray(value) || value.length === 0) {
    return null
  }

  return (
    <ul className="detail-list">
      {value.map((item, index) => (
        <li key={index}>{text(item)}</li>
      ))}
    </ul>
  )
}

function App() {
  const [session, setSession] = useState<Session | null>(null)
  const [initializing, setInitializing] = useState(true)
  const [page, setPage] = useState<Page>('home')
  const [authMode, setAuthMode] = useState<AuthMode>('login')

  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')

  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')

  const [cases, setCases] = useState<CaseSummary[]>([])
  const [selectedCase, setSelectedCase] =
    useState<RecoveryCase | null>(null)

  const [description, setDescription] = useState('')
  const [country, setCountry] = useState('')
  const [language, setLanguage] = useState('')
  const [files, setFiles] = useState<File[]>([])

  const [privacyConsent, setPrivacyConsent] = useState(false)
  const [visionConsent, setVisionConsent] = useState(false)
  const [analysisConsent, setAnalysisConsent] = useState(false)
  const [additionalInformation, setAdditionalInformation] = useState('')
  const [retryConsent, setRetryConsent] = useState(false)

  const [followupReason, setFollowupReason] = useState('')
  const [followupDate, setFollowupDate] = useState('')

  const [editingDraft, setEditingDraft] = useState<Data | null>(null)
  const [draftSubject, setDraftSubject] = useState('')
  const [draftBody, setDraftBody] = useState('')

  useEffect(() => {
    let active = true

    supabase.auth.getSession().then(({ data, error }) => {
      if (!active) return

      if (error) {
        setError('Unable to restore your session.')
      }

      setSession(data.session)
      setInitializing(false)
    }).catch(() => {
      if (active) {
        setError('Unable to initialize authentication.')
        setInitializing(false)
      }
    })

    const { data: { subscription } } =
      supabase.auth.onAuthStateChange((event, nextSession) => {
        setSession(nextSession)
        setInitializing(false)

        if (event === 'PASSWORD_RECOVERY') {
          setAuthMode('password')
          setPage('auth')
        }

        if (event === 'SIGNED_OUT') {
          setCases([])
          setSelectedCase(null)
          setEditingDraft(null)
          setAdditionalInformation('')
          setRetryConsent(false)
          setPage('home')
        }
      })

    return () => {
      active = false
      subscription.unsubscribe()
    }
  }, [])

  useEffect(() => {
    if (!session || page !== 'dashboard') return

    let active = true

    api.listCases(100, 0)
      .then((result) => {
        if (active) setCases(result)
      })
      .catch((error) => {
        if (active) setError(errorMessage(error))
      })

    return () => {
      active = false
    }
  }, [session, page])

  function navigate(next: Page) {
    setError('')
    setNotice('')
    setPage(next)
    window.scrollTo(0, 0)
  }

  function start() {
    if (session) {
      navigate('dashboard')
    } else {
      setAuthMode('signup')
      navigate('auth')
    }
  }

  async function run(
    operation: () => Promise<void>
  ) {
    if (busy) return

    setBusy(true)
    setError('')
    setNotice('')

    try {
      await operation()
    } catch (error) {
      setError(errorMessage(error))
    } finally {
      setBusy(false)
    }
  }

  async function handleAuth(event: FormEvent) {
    event.preventDefault()

    await run(async () => {
      if (authMode === 'reset') {
        const { error } = await resetPassword(email)
        if (error) throw error

        setNotice(
          'If an account exists, check your email for recovery instructions.'
        )
        return
      }

      if (authMode === 'password') {
        const { error } = await updatePassword(password)
        if (error) throw error

        setPassword('')
        navigate('dashboard')
        setNotice('Password updated successfully.')
        return
      }

      if (authMode === 'signup') {
        const { data, error } =
          await signUp(email, password)

        if (error) throw error

        setPassword('')

        if (data.session) {
          navigate('dashboard')
        } else {
          setNotice(
            'Check your email to confirm your account.'
          )
        }

        return
      }

      const { error } = await signIn(email, password)
      if (error) throw error

      setPassword('')
      navigate('dashboard')
    })
  }

  async function logout() {
    await run(async () => {
      const { error } = await signOut()
      if (error) throw error

      setDescription('')
      setFiles([])
      setPassword('')
      setPrivacyConsent(false)
      setVisionConsent(false)
      setAnalysisConsent(false)
      setDraftBody('')
      setDraftSubject('')
      navigate('home')
    })
  }

  async function openCase(caseId: string) {
    await run(async () => {
      const result = await api.getCase(caseId)

      setSelectedCase(result)
      setEditingDraft(null)
      setAnalysisConsent(false)
      setAdditionalInformation('')
      setRetryConsent(false)
      navigate('case')
    })
  }

  async function refreshCases() {
    await run(async () => {
      setCases(await api.listCases(100, 0))
    })
  }

  async function createCase(event: FormEvent) {
    event.preventDefault()

    if (!privacyConsent) {
      setError('Please review and accept the data processing notice.')
      return
    }

    if (country && !/^[A-Za-z]{2}$/.test(country.trim())) {
      setError('Enter a valid two-letter country code.')
      return
    }

    await run(async () => {
      const result = await api.createCase({
        description,
        files,
        allowAiVision: visionConsent,
        language: language.trim() || undefined,
        countryCode: country.trim() || undefined,
        locale: navigator.language,
        timezone:
          Intl.DateTimeFormat().resolvedOptions().timeZone,
      })

      setSelectedCase(result.case)
      setAdditionalInformation('')
      setRetryConsent(false)
      setDescription('')
      setFiles([])
      setPrivacyConsent(false)
      setVisionConsent(false)
      setAnalysisConsent(false)

      navigate('case')

      if (result.intake.failures.length > 0) {
        setNotice(
          result.intake.failures
            .map((item) => `${item.filename}: ${item.message}`)
            .join('\n')
        )
      } else {
        setNotice('Your case has been created.')
      }
    })
  }

  async function mutateCase(
    operation: (current: RecoveryCase) => Promise<RecoveryCase>
  ) {
    if (!selectedCase) return

    await run(async () => {
      const updated = await operation(selectedCase)
      setSelectedCase(updated)
    })
  }

  async function processCase() {
    if (!analysisConsent) {
      setError('Please authorize AI processing first.')
      return
    }

    await mutateCase((current) =>
      api.processCase(
        current.case_id,
        current.version,
        analysisConsent
      )
    )
  }

  async function retryCase(event: FormEvent) {
    event.preventDefault()

    if (!selectedCase || busy || !canRetry) return

    if (!retryConsent) {
      setError('Please authorize AI reprocessing first.')
      return
    }

    const information = additionalInformation.trim()

    if (
      Array.from(selectedCase.state.user_description).length +
      (information ? Array.from(information).length + 26 : 0) >
      10000
    ) {
      setError('The combined case description exceeds 10,000 characters.')
      return
    }

    await run(async () => {
      setRetryConsent(false)

      const updated = await api.retryCase(
        selectedCase.case_id,
        selectedCase.version,
        true,
        information || undefined
      )

      setSelectedCase(updated)
      setAdditionalInformation('')
      setAnalysisConsent(false)

      if (updated.status === 'awaiting_approval') {
        setNotice('Your case has been updated. Review your recovery plan.')
      } else if (updated.status === 'needs_information') {
        setNotice('Your case still needs additional information.')
      } else if (updated.status === 'failed') {
        setError('Analysis could not be completed. Please try again later.')
      } else {
        setNotice('Your case has been updated.')
      }
    })
  }

  function editDraft(draft: Data) {
    setEditingDraft(draft)
    setDraftSubject(text(draft.subject))
    setDraftBody(text(draft.body))
  }

  async function saveDraft(event: FormEvent) {
    event.preventDefault()

    if (!editingDraft || !selectedCase) return

    await run(async () => {
      const updated = await api.editDraft(
        selectedCase.case_id,
        selectedCase.version,
        text(editingDraft.action_id),
        draftSubject,
        draftBody,
        text(editingDraft.draft_id),
        Number(editingDraft.version)
      )

      setSelectedCase(updated)
      setEditingDraft(null)
      setDraftSubject('')
      setDraftBody('')
      setNotice('Draft saved. Previous approval is no longer valid.')
    })
  }

  async function copyDraft(draft: Data) {
    await run(async () => {
      await navigator.clipboard.writeText(
        `${text(draft.subject)}\n\n${text(draft.body)}`
      )

      setNotice('Complaint copied to clipboard.')
    })
  }

  async function completeAction(actionId: string) {
    const result = window.prompt(
      'Describe what you actually did and any response received.'
    )

    if (!result?.trim()) return

    const confirmed = window.confirm(
      'Confirm that you personally completed this action.'
    )

    if (!confirmed) return

    await mutateCase((current) =>
      api.completeAction(
        current.case_id,
        current.version,
        actionId,
        true,
        result.trim()
      )
    )
  }

  async function scheduleFollowup(event: FormEvent) {
    event.preventDefault()

    const date = new Date(followupDate)

    if (
      !followupReason.trim() ||
      Number.isNaN(date.getTime()) ||
      date.getTime() <= Date.now()
    ) {
      setError('Enter a reason and a future follow-up date.')
      return
    }

    if (!selectedCase) return

    await run(async () => {
      const updated = await api.scheduleFollowup(
        selectedCase.case_id,
        selectedCase.version,
        followupReason.trim(),
        date.toISOString()
      )

      setSelectedCase(updated)
      setFollowupReason('')
      setFollowupDate('')
      setNotice('Follow-up saved to your case.')
    })
  }

  async function completeFollowup(followupId: string) {
    const response = window.prompt(
      'What happened during this follow-up?'
    )

    if (!response?.trim()) return

    await mutateCase((current) =>
      api.completeFollowup(
        current.case_id,
        current.version,
        followupId,
        response.trim()
      )
    )
  }

  async function resolveCase() {
    const summary = window.prompt(
      'Describe how your issue was resolved.'
    )

    if (!summary?.trim()) return

    if (!window.confirm('Mark this case as resolved?')) return

    await mutateCase((current) =>
      api.resolveCase(
        current.case_id,
        current.version,
        true,
        summary.trim()
      )
    )
  }

  async function deleteCase() {
    if (!selectedCase) return

    const confirmed = window.confirm(
      'Permanently delete this case and its saved evidence? This cannot be undone.'
    )

    if (!confirmed) return

    await run(async () => {
      await api.deleteCase(
        selectedCase.case_id,
        selectedCase.version,
        true
      )

      setSelectedCase(null)
      setEditingDraft(null)
      setAdditionalInformation('')
      setRetryConsent(false)
      setDraftBody('')
      setDraftSubject('')
      navigate('dashboard')
      setNotice('Case deleted.')
    })
  }

  const state = selectedCase?.state
  const analysis = asObject(state?.analysis)
  const plan = asObject(state?.recovery_plan)
  const actions = asList(plan.actions)
  const drafts = asList(state?.drafts)
  const approvals = asList(state?.approval_records)
  const financial = asObject(analysis.financial_details)

  const isClosed = ['resolved', 'cancelled', 'failed']
    .includes(selectedCase?.status || '')

  const canProcess = ['created', 'collecting_evidence']
    .includes(selectedCase?.status || '')

  const canRetry = Boolean(
    state &&
    ['needs_information', 'failed']
      .includes(selectedCase?.status || '') &&
    state.drafts.length === 0 &&
    state.approval_records.length === 0 &&
    state.execution_records.length === 0 &&
    state.followups.length === 0
  )

  const remainingInformationLength = Math.max(
    0,
    10000 - Array.from(state?.user_description || '').length - 26
  )

  if (initializing) {
    return (
      <main className="loading-screen">
        <Loader2 className="spinner" />
        <h2>Loading Retrivo</h2>
      </main>
    )
  }

  return (
    <div className="app-shell">
      <header className="navbar">
        <button
          className="brand"
          disabled={busy}
          onClick={() => navigate('home')}
        >
          <ShieldCheck size={30} />
          <span>retrivo.</span>
        </button>

        <nav className="nav-actions">
          {session ? (
            <>
              <button
                className="btn btn-secondary"
                disabled={busy}
                onClick={() => navigate('dashboard')}
              >
                My cases
              </button>

              <button
                className="btn btn-secondary"
                disabled={busy}
                onClick={logout}
              >
                <LogOut size={16} />
                Sign out
              </button>
            </>
          ) : (
            <>
              <button
                className="btn btn-secondary"
                disabled={busy}
                onClick={() => {
                  setAuthMode('login')
                  navigate('auth')
                }}
              >
                Sign in
              </button>

              <button
                className="btn btn-primary"
                disabled={busy}
                onClick={start}
              >
                Get started
              </button>
            </>
          )}
        </nav>
      </header>

      <main className="main-content">
        {error && (
          <div className="alert alert-error" role="alert">
            <AlertCircle size={20} />
            <span>{error}</span>
          </div>
        )}

        {notice && (
          <div className="alert alert-success" role="status">
            <CheckCircle2 size={20} />
            <span>{notice}</span>
          </div>
        )}

        {busy && (
          <div className="processing-banner" role="status">
            <Loader2 className="spinner" size={18} />
            Processing your request. Please wait.
          </div>
        )}

        {page === 'home' && (
          <>
            <section className="hero">
              <span className="eyebrow">
                <Sparkles size={16} />
                AI-powered consumer recovery
              </span>

              <h1>
                Get back<br />
                <span>what's yours.</span>
              </h1>

              <p>
                Unresolved refunds, incorrect charges,
                missing orders or billing disputes?
                Understand your situation and take
                informed action with Retrivo.
              </p>

              <button
                className="btn btn-primary btn-large"
                disabled={busy}
                onClick={start}
              >
                Start your recovery
                <ArrowRight size={20} />
              </button>

              <div className="trust-row">
                <span>
                  <ShieldCheck size={16} />
                  You stay in control
                </span>

                <span>
                  <Globe2 size={16} />
                  International case support
                </span>

                <span>
                  <LockKeyhole size={16} />
                  Approval before action
                </span>
              </div>
            </section>

            <section className="features-grid">
              <article className="feature-card">
                <Upload size={28} />
                <h3>Share your evidence</h3>
                <p>
                  Upload supported receipts, documents
                  and screenshots, or describe your issue.
                </p>
              </article>

              <article className="feature-card">
                <Sparkles size={28} />
                <h3>Understand your case</h3>
                <p>
                  AI organizes the available information,
                  identifies gaps and suggests next steps.
                </p>
              </article>

              <article className="feature-card">
                <FileText size={28} />
                <h3>Take informed action</h3>
                <p>
                  Review complaint drafts, approve actions
                  and track your recovery progress.
                </p>
              </article>
            </section>

            <section className="disclaimer">
              Retrivo provides AI-assisted consumer guidance,
              not legal or financial advice. Recovery outcomes
              are not guaranteed.
            </section>
          </>
        )}

        {page === 'auth' && (
          <section className="auth-wrapper">
            <div className="auth-card">
              <ShieldCheck size={38} />

              <h1>
                {authMode === 'signup'
                  ? 'Create your account'
                  : authMode === 'reset'
                    ? 'Recover your account'
                    : authMode === 'password'
                      ? 'Choose a new password'
                      : 'Welcome back'}
              </h1>

              <p>
                Manage your consumer recovery cases
                in one place.
              </p>

              <form onSubmit={handleAuth}>
                {authMode !== 'password' && (
                  <label>
                    Email address
                    <input
                      type="email"
                      autoComplete="email"
                      value={email}
                      onChange={(event) =>
                        setEmail(event.target.value)
                      }
                      required
                      disabled={busy}
                      placeholder="you@example.com"
                    />
                  </label>
                )}

                {authMode !== 'reset' && (
                  <label>
                    Password
                    <input
                      type="password"
                      autoComplete={
                        authMode === 'login'
                          ? 'current-password'
                          : 'new-password'
                      }
                      value={password}
                      onChange={(event) =>
                        setPassword(event.target.value)
                      }
                      minLength={
                        authMode === 'login' ? 1 : 8
                      }
                      required
                      disabled={busy}
                      placeholder="Enter your password"
                    />
                  </label>
                )}

                <button
                  className="btn btn-primary full-width"
                  disabled={busy}
                  type="submit"
                >
                  {authMode === 'signup'
                    ? 'Create account'
                    : authMode === 'reset'
                      ? 'Send recovery email'
                      : authMode === 'password'
                        ? 'Update password'
                        : 'Sign in'}
                </button>
              </form>

              {authMode !== 'password' && (
                <div className="auth-links">
                  <button
                    className="text-button"
                    disabled={busy}
                    onClick={() => {
                      setError('')
                      setNotice('')
                      setAuthMode(
                        authMode === 'login'
                          ? 'signup'
                          : 'login'
                      )
                    }}
                  >
                    {authMode === 'login'
                      ? 'New to Retrivo? Create an account'
                      : 'Back to sign in'}
                  </button>

                  {authMode === 'login' && (
                    <button
                      className="text-button"
                      disabled={busy}
                      onClick={() => {
                        setError('')
                        setNotice('')
                        setAuthMode('reset')
                      }}
                    >
                      Forgot password?
                    </button>
                  )}
                </div>
              )}
            </div>
          </section>
        )}

        {page === 'dashboard' && session && (
          <section className="dashboard">
            <div className="page-heading">
              <div>
                <span className="eyebrow">
                  Your recovery workspace
                </span>
                <h1>My cases</h1>
                <p>{session.user.email}</p>
              </div>

              <button
                className="btn btn-primary"
                disabled={busy}
                onClick={() => navigate('new')}
              >
                <Plus size={18} />
                New case
              </button>
            </div>

            <div className="stats-grid">
              <div className="stat-card">
                <FolderOpen size={22} />
                <strong>{cases.length}</strong>
                <span>Loaded cases</span>
              </div>

              <div className="stat-card">
                <Clock size={22} />
                <strong>
                  {cases.filter((item) =>
                    !['resolved', 'cancelled', 'failed']
                      .includes(item.status)
                  ).length}
                </strong>
                <span>Active cases</span>
              </div>

              <div className="stat-card">
                <CheckCircle2 size={22} />
                <strong>
                  {cases.filter((item) =>
                    item.status === 'resolved'
                  ).length}
                </strong>
                <span>Resolved cases</span>
              </div>
            </div>

            <div className="section-heading">
              <h2>Your recovery cases</h2>

              <button
                className="btn btn-secondary"
                disabled={busy}
                onClick={refreshCases}
              >
                <RefreshCw size={16} />
                Refresh
              </button>
            </div>

            {cases.length === 0 ? (
              <div className="empty-state">
                <FolderOpen size={42} />
                <h3>No cases to display</h3>
                <p>Create a case to start your recovery.</p>

                <button
                  className="btn btn-primary"
                  disabled={busy}
                  onClick={() => navigate('new')}
                >
                  Create your first case
                </button>
              </div>
            ) : (
              <div className="case-list">
                {cases.map((item) => (
                  <button
                    className="case-card"
                    key={item.case_id}
                    disabled={busy}
                    onClick={() => openCase(item.case_id)}
                  >
                    <FileText size={24} />

                    <div className="case-card-content">
                      <strong>
                        Case {item.case_id.slice(0, 12)}
                      </strong>
                      <span>
                        Updated {formatDate(item.updated_at)}
                      </span>
                    </div>

                    <Status value={item.status} />
                    <ArrowRight size={18} />
                  </button>
                ))}
              </div>
            )}
          </section>
        )}

        {page === 'new' && session && (
          <section className="form-page">
            <button
              className="text-button"
              disabled={busy}
              onClick={() => navigate('dashboard')}
            >
              <ArrowLeft size={16} />
              Back to cases
            </button>

            <div className="page-heading">
              <div>
                <h1>Start a recovery case</h1>
                <p>Tell us what happened.</p>
              </div>
            </div>

            <form
              className="panel case-form"
              onSubmit={createCase}
            >
              <label>
                Describe your issue
                <textarea
                  value={description}
                  onChange={(event) =>
                    setDescription(event.target.value)
                  }
                  placeholder="Explain what happened, what you paid, what was promised and what you want resolved."
                  maxLength={10000}
                  required
                  disabled={busy}
                  rows={7}
                />
              </label>

              <div className="form-grid">
                <label>
                  Your country code (optional)
                  <input
                    value={country}
                    onChange={(event) =>
                      setCountry(event.target.value.toUpperCase())
                    }
                    maxLength={2}
                    placeholder="IN, US, GB, DE..."
                    disabled={busy}
                  />
                </label>

                <label>
                  Preferred response language (optional)
                  <input
                    value={language}
                    onChange={(event) =>
                      setLanguage(event.target.value)
                    }
                    maxLength={50}
                    placeholder="English, Tamil, Spanish..."
                    disabled={busy}
                  />
                </label>
              </div>

              <label className="upload-area">
                <Upload size={30} />
                <strong>Upload supporting evidence</strong>

                <span>
                  Optional. Up to 10 files, 10 MB per file,
                  25 MB total.
                </span>

                <input
                  type="file"
                  multiple
                  accept=".pdf,.docx,.xlsx,.csv,.txt,.eml,.html,.htm,.json,.xml,.jpg,.jpeg,.png,.webp"
                  disabled={busy}
                  onChange={(event) =>
                    setFiles(
                      Array.from(event.target.files || [])
                    )
                  }
                />
              </label>

              {files.length > 0 && (
                <div className="file-list">
                  {files.map((file, index) => (
                    <div
                      className="file-item"
                      key={`${file.name}-${index}`}
                    >
                      <FileText size={18} />
                      <span>{file.name}</span>
                      <span>
                        {(file.size / 1024).toFixed(1)} KB
                      </span>

                      <button
                        type="button"
                        className="text-button"
                        disabled={busy}
                        onClick={() =>
                          setFiles((current) =>
                            current.filter((_, i) => i !== index)
                          )
                        }
                      >
                        Remove
                      </button>
                    </div>
                  ))}
                </div>
              )}

              <div className="privacy-notice">
                <LockKeyhole size={22} />
                <div>
                  <strong>Before uploading</strong>
                  <p>
                    Remove passwords, PINs, OTPs, full payment card
                    numbers and unnecessary personal information.
                  </p>
                  <p>
                    Uploaded documents are processed temporarily.
                    Retrivo does not permanently store original files.
                    Extracted text, case details and generated results
                    are stored in your account database.
                  </p>
                  <p>
                    When you authorize AI processing, relevant text,
                    images or rendered document pages may be sent to
                    external AI providers. Their own data handling
                    and retention policies may apply.
                  </p>
                  <p>
                    You can delete your case from your account.
                    This does not necessarily remove information
                    already processed by external providers.
                  </p>
                  <p>
                    Retrivo provides informational assistance,
                    not professional legal advice or guaranteed
                    financial recovery. Review all AI-generated
                    information before taking action.
                    External actions require your approval
                    and are not submitted automatically.
                  </p>
                </div>
              </div>

              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={privacyConsent}
                  onChange={(event) =>
                    setPrivacyConsent(event.target.checked)
                  }
                  disabled={busy}
                  required
                />

                <span>
                  I understand and authorize the extraction
                  and storage of my submitted case information.
                </span>
              </label>

              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={visionConsent}
                  onChange={(event) =>
                    setVisionConsent(event.target.checked)
                  }
                  disabled={busy}
                />

                <span>
                  Allow AI providers to process images and
                  scanned documents when necessary.
                </span>
              </label>

              <button
                className="btn btn-primary"
                type="submit"
                disabled={busy || !privacyConsent}
              >
                Create recovery case
                <ArrowRight size={18} />
              </button>
            </form>
          </section>
        )}

        {page === 'case' && session && selectedCase && state && (
          <section className="case-workspace">
            <button
              className="text-button"
              disabled={busy}
              onClick={() => navigate('dashboard')}
            >
              <ArrowLeft size={16} />
              Back to cases
            </button>

            <div className="page-heading">
              <div>
                <span className="eyebrow">
                  Recovery workspace
                </span>

                <h1>
                  {text(analysis.merchant_name) ||
                    humanize(state.case_type)}
                </h1>

                <Status value={selectedCase.status} />
              </div>

              <button
                className="btn btn-secondary"
                disabled={busy}
                onClick={() => openCase(selectedCase.case_id)}
              >
                <RefreshCw size={16} />
                Refresh
              </button>
            </div>

            <Panel title="Your issue">
              <p className="preserve-text">
                {state.user_description}
              </p>
            </Panel>

            <Panel title="Supporting evidence">
              {state.evidence.length === 0 ? (
                <p>No supporting documents uploaded.</p>
              ) : (
                <div className="evidence-list">
                  {state.evidence.map((item, index) => (
                    <div className="evidence-item" key={index}>
                      <FileText size={20} />

                      <div>
                        <strong>
                          {text(item.source_name) ||
                            'Submitted evidence'}
                        </strong>
                        <p>{humanize(item.evidence_type)}</p>
                        <p>{text(item.summary)}</p>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </Panel>

            {canProcess && (
              <Panel title="Analyze your case">
                <p>
                  AI will review your issue and extracted
                  evidence to prepare a recovery strategy.
                  AI findings may contain errors.
                </p>

                <label className="checkbox-row">
                  <input
                    type="checkbox"
                    checked={analysisConsent}
                    onChange={(event) =>
                      setAnalysisConsent(event.target.checked)
                    }
                    disabled={busy}
                  />

                  <span>
                    I authorize relevant case information
                    to be processed by AI providers.
                  </span>
                </label>

                <button
                  className="btn btn-primary"
                  disabled={busy || !analysisConsent}
                  onClick={processCase}
                >
                  <Sparkles size={18} />
                  Analyze my case
                </button>
              </Panel>
            )}

            {state.missing_information.length > 0 && (
              <Panel title="Information needed">
                <StringList value={state.missing_information} />

                <p>
                  {canRetry
                    ? 'Provide any available details below to continue your existing case.'
                    : 'Review these missing details before taking further action.'}
                </p>
              </Panel>
            )}

            {canRetry && (
              <Panel title="Continue your recovery">
                <p>
                  Retry your analysis or provide additional
                  information. Your existing case and supporting
                  documents will be retained.
                </p>

                <form className="case-form" onSubmit={retryCase}>
                  <label>
                    Additional information (optional)

                    <textarea
                      value={additionalInformation}
                      onChange={(event) =>
                        setAdditionalInformation(event.target.value)
                      }
                      placeholder="Provide missing details, dates, references or updates in your preferred language."
                      rows={6}
                      maxLength={remainingInformationLength}
                      disabled={busy || remainingInformationLength === 0}
                    />
                  </label>

                  <p>
                    {Array.from(additionalInformation).length}
                    {' / '}
                    {remainingInformationLength} characters
                  </p>

                  <div className="privacy-notice">
                    <LockKeyhole size={22} />

                    <div>
                      <strong>Protect your information</strong>
                      <p>
                        Do not include passwords, PINs, OTPs,
                        full card numbers or unnecessary personal
                        information. Additional information will
                        be saved to your case and relevant content
                        may be sent to external AI providers
                        when you authorize analysis.
                      </p>
                    </div>
                  </div>

                  <label className="checkbox-row">
                    <input
                      type="checkbox"
                      checked={retryConsent}
                      onChange={(event) =>
                        setRetryConsent(event.target.checked)
                      }
                      disabled={busy}
                      required
                    />

                    <span>
                      I authorize AI providers to reprocess my
                      relevant case information and additional details.
                    </span>
                  </label>

                  <button
                    className="btn btn-primary"
                    type="submit"
                    disabled={busy || !retryConsent}
                  >
                    <RefreshCw size={18} />

                    {additionalInformation.trim()
                      ? 'Update and analyze'
                      : 'Retry analysis'}
                  </button>
                </form>
              </Panel>
            )}

            {state.analysis && (
              <Panel title="AI case analysis">
                <p className="preserve-text">
                  {text(analysis.issue_summary)}
                </p>

                {text(analysis.root_cause) && (
                  <div className="detail-block">
                    <h3>Possible root cause</h3>
                    <p>{text(analysis.root_cause)}</p>
                  </div>
                )}

                <div className="detail-block">
                  <h3>Financial details</h3>

                  {asList(financial.monetary_amounts).length > 0
                    ? asList(financial.monetary_amounts)
                      .map((amount, index) => (
                        <p key={index}>
                          {humanize(amount.amount_type)}:
                          {' '}
                          {text(amount.original_text) ||
                            'Amount requires verification'}

                        </p>
                      ))
                    : <p>No reliable amount identified.</p>}

                  {financial.multiple_currencies_detected === true && (
                    <p>
                      Multiple currencies detected.
                      Amounts have not been combined.
                    </p>
                  )}

                  <StringList value={financial.uncertainties} />
                </div>

                <div className="detail-block">
                  <h3>Evidence-backed findings</h3>

                  {asList(analysis.evidence_backed_facts).length > 0 ? (
                    <ul className="detail-list">
                      {asList(analysis.evidence_backed_facts).map(
                        (fact, index) => (
                          <li key={index}>
                            {text(fact.statement)}
                            {' '}
                            <small>
                              ({humanize(fact.source)})
                            </small>
                          </li>
                        )
                      )}
                    </ul>
                  ) : (
                    <p>No evidence-backed findings available.</p>
                  )}

                  <small>
                    Findings are based on supplied evidence
                    and are not independently verified.
                  </small>
                </div>

                <div className="detail-block">
                  <h3>Risks and uncertainties</h3>
                  <StringList value={analysis.risk_factors} />
                  <StringList value={analysis.uncertainties} />
                  <StringList value={analysis.conflicting_information} />
                </div>
              </Panel>
            )}

            {state.timeline.length > 0 && (
              <Panel title="Evidence timeline">
                <div className="timeline">
                  {state.timeline.map((event, index) => (
                    <div className="timeline-item" key={index}>
                      <Clock size={18} />

                      <div>
                        <strong>
                          {asObject(event.international_date).ambiguous === true
                            ? (
                                text(asObject(event.international_date).original_text) ||
                                'Date uncertain'
                              )
                            : (
                                text(asObject(event.international_date).original_text) ||
                                text(event.event_date) ||
                                'Date uncertain'
                              )}
                        </strong>

                        <p>{text(event.description)}</p>
                      </div>
                    </div>
                  ))}
                </div>
              </Panel>
            )}

            {state.recovery_plan && (
              <Panel title="Your recovery plan">
                <h3>{text(plan.objective)}</h3>
                <p>{text(plan.strategy)}</p>

                <StringList value={plan.limitations} />

                {Array.isArray(plan.official_source_urls) &&
                  plan.official_source_urls.length > 0 && (
                    <div className="detail-block">
                      <h3>Official reference websites</h3>

                      {plan.official_source_urls.map((source, index) => {
                        const url = safeUrl(source)

                        return url ? (
                          <p key={index}>
                            <a
                              href={url}
                              target="_blank"
                              rel="noopener noreferrer"
                            >
                              {url}
                            </a>
                          </p>
                        ) : null
                      })}

                      <p>
                        Verify eligibility and applicable rules
                        directly with the relevant authority.
                      </p>
                    </div>
                  )}

                <div className="action-list">
                  {actions.map((action, index) => {
                    const actionId = text(action.action_id)
                    const status = text(action.status)

                    const draft = drafts
                      .filter((item) =>
                        text(item.action_id) === actionId
                      )
                      .sort((a, b) =>
                        Number(b.version) - Number(a.version)
                      )[0]

                    const pendingApproval = approvals.find(
                      (item) =>
                        text(item.action_id) === actionId &&
                        text(item.status) === 'pending'
                    )

                    const dependencies =
                      Array.isArray(action.dependencies)
                        ? action.dependencies
                        : []

                    const dependenciesComplete =
                      dependencies.every((dependency) =>
                        actions.some((item) =>
                          item.action_id === dependency &&
                          item.status === 'completed'
                        )
                      )

                    return (
                      <article
                        className="action-card"
                        key={actionId || index}
                      >
                        <div className="section-heading">
                          <h3>
                            {index + 1}. {text(action.title)}
                          </h3>
                          <Status value={status} />
                        </div>

                        <p>{text(action.description)}</p>
                        <p>{text(action.reason)}</p>

                        {!dependenciesComplete && (
                          <p>
                            Complete the required earlier
                            actions before approving this step.
                          </p>
                        )}

                        {draft && (
                          <div className="draft-preview">
                            <span className="eyebrow">
                              Complaint draft · Version {text(draft.version)}
                            </span>

                            <h4>{text(draft.subject)}</h4>

                            <p className="preserve-text">
                              {text(draft.body)}
                            </p>

                            <div className="button-row">
                              {!isClosed &&
                                ['pending', 'rejected', 'awaiting_approval', 'approved']
                                  .includes(status) && (
                                  <button
                                    className="btn btn-secondary"
                                    disabled={busy}
                                    onClick={() => editDraft(draft)}
                                  >
                                    Edit draft
                                  </button>
                                )}

                              {status === 'approved' && (
                                <button
                                  className="btn btn-secondary"
                                  disabled={busy}
                                  onClick={() => copyDraft(draft)}
                                >
                                  <Copy size={16} />
                                  Copy approved draft
                                </button>
                              )}
                            </div>
                          </div>
                        )}

                        {!isClosed && (
                          <div className="button-row">
                            {['pending', 'rejected'].includes(status) &&
                              dependenciesComplete && (
                                <button
                                  className="btn btn-primary"
                                  disabled={busy}
                                  onClick={() =>
                                    mutateCase((current) =>
                                      api.requestApproval(
                                        current.case_id,
                                        current.version,
                                        actionId
                                      )
                                    )
                                  }
                                >
                                  Review for approval
                                </button>
                              )}

                            {pendingApproval && (
                              <>
                                <button
                                  className="btn btn-primary"
                                  disabled={busy}
                                  onClick={() =>
                                    mutateCase((current) =>
                                      api.decideApproval(
                                        current.case_id,
                                        current.version,
                                        text(pendingApproval.approval_id),
                                        true
                                      )
                                    )
                                  }
                                >
                                  Approve action
                                </button>

                                <button
                                  className="btn btn-secondary"
                                  disabled={busy}
                                  onClick={() =>
                                    mutateCase((current) =>
                                      api.decideApproval(
                                        current.case_id,
                                        current.version,
                                        text(pendingApproval.approval_id),
                                        false
                                      )
                                    )
                                  }
                                >
                                  Reject
                                </button>
                              </>
                            )}

                            {status === 'approved' && (
                              <button
                                className="btn btn-primary"
                                disabled={busy}
                                onClick={() => completeAction(actionId)}
                              >
                                <CheckCircle2 size={16} />
                                Record completed action
                              </button>
                            )}
                          </div>
                        )}
                      </article>
                    )
                  })}
                </div>

                <p className="disclaimer">
                  Retrivo does not automatically send complaints
                  or submit disputes. You must review and carry
                  out approved actions yourself.
                </p>
              </Panel>
            )}

            {editingDraft && !isClosed && (
              <Panel title="Edit complaint draft">
                <form className="case-form" onSubmit={saveDraft}>
                  <label>
                    Subject
                    <input
                      value={draftSubject}
                      onChange={(event) =>
                        setDraftSubject(event.target.value)
                      }
                      maxLength={250}
                      required
                      disabled={busy}
                    />
                  </label>

                  <label>
                    Complaint
                    <textarea
                      value={draftBody}
                      onChange={(event) =>
                        setDraftBody(event.target.value)
                      }
                      maxLength={10000}
                      rows={12}
                      required
                      disabled={busy}
                    />
                  </label>

                  <p>
                    Saving changes invalidates previous approval.
                  </p>

                  <div className="button-row">
                    <button
                      className="btn btn-primary"
                      type="submit"
                      disabled={busy}
                    >
                      Save draft
                    </button>

                    <button
                      className="btn btn-secondary"
                      type="button"
                      disabled={busy}
                      onClick={() => setEditingDraft(null)}
                    >
                      Cancel
                    </button>
                  </div>
                </form>
              </Panel>
            )}

            {state.recovery_plan && (
              <Panel title="Follow-ups">
                <p>
                  Track when you need to check your case.
                  Automatic notifications are not enabled.
                </p>

                {state.followups.map((item, index) => {
                  const completed = item.completed === true
                  const scheduled = new Date(
                    text(item.scheduled_at)
                  )

                  const due =
                    !completed &&
                    !Number.isNaN(scheduled.getTime()) &&
                    scheduled.getTime() <= Date.now()

                  return (
                    <div className="followup-item" key={index}>
                      <Clock size={20} />

                      <div>
                        <strong>{text(item.reason)}</strong>
                        {text(item.scheduled_at) ? (
                          <p>{formatDate(item.scheduled_at)}</p>
                        ) : text(item.created_at) ? (
                          <p>Recorded: {formatDate(item.created_at)}</p>
                        ) : null}

                        <Status
                          value={
                            completed
                              ? 'completed'
                              : due
                                ? 'due'
                                : 'scheduled'
                          }
                        />

                        {text(item.response_summary) && (
                          <p>{text(item.response_summary)}</p>
                        )}
                      </div>

                      {!completed && !isClosed && (
                        <button
                          className="btn btn-secondary"
                          disabled={busy}
                          onClick={() =>
                            completeFollowup(text(item.followup_id))
                          }
                        >
                          Complete
                        </button>
                      )}
                    </div>
                  )
                })}

                {!isClosed && (
                  <form
                    className="case-form"
                    onSubmit={scheduleFollowup}
                  >
                    <label>
                      Follow-up reason
                      <input
                        value={followupReason}
                        onChange={(event) =>
                          setFollowupReason(event.target.value)
                        }
                        required
                        maxLength={5000}
                        disabled={busy}
                        placeholder="Check merchant refund status"
                      />
                    </label>

                    <label>
                      Follow-up date and local time
                      <input
                        type="datetime-local"
                        value={followupDate}
                        onChange={(event) =>
                          setFollowupDate(event.target.value)
                        }
                        required
                        disabled={busy}
                      />
                    </label>

                    <button
                      className="btn btn-primary"
                      type="submit"
                      disabled={busy}
                    >
                      <Clock size={16} />
                      Schedule follow-up
                    </button>
                  </form>
                )}
              </Panel>
            )}

            <Panel title="Manage your case">
              <div className="button-row">
                {!isClosed && state.recovery_plan && (
                  <button
                    className="btn btn-primary"
                    disabled={busy}
                    onClick={resolveCase}
                  >
                    <CheckCircle2 size={18} />
                    Mark as resolved
                  </button>
                )}

                <button
                  className="btn btn-danger"
                  disabled={busy}
                  onClick={deleteCase}
                >
                  <Trash2 size={18} />
                  Delete case
                </button>
              </div>
            </Panel>
          </section>
        )}
      </main>

      <footer className="footer">
        <div className="footer-brand">
          <ShieldCheck size={20} />
          <strong>retrivo.</strong>
        </div>

        <p>Get back what's yours.</p>

        <span>
          © {new Date().getFullYear()} Retrivo
        </span>
      </footer>
    </div>
  )
}

export default App
