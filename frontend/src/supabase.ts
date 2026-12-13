import { createClient } from '@supabase/supabase-js'

const supabaseUrl = import.meta.env.VITE_SUPABASE_URL
const supabaseKey = import.meta.env.VITE_SUPABASE_PUBLISHABLE_KEY

if (!supabaseUrl || !supabaseKey) {
  throw new Error(
    'Supabase environment configuration is missing.'
  )
}

if (!supabaseKey.startsWith('sb_publishable_')) {
  throw new Error(
    'Only a Supabase publishable key is allowed in the frontend.'
  )
}

export const supabase = createClient(
  supabaseUrl,
  supabaseKey,
  {
    auth: {
      persistSession: true,
      autoRefreshToken: true,
      detectSessionInUrl: true,
      flowType: 'pkce',
    },
  }
)

export async function signUp(
  email: string,
  password: string
) {
  return supabase.auth.signUp({
    email: email.trim(),
    password,
    options: {
      emailRedirectTo: window.location.origin,
    },
  })
}

export async function signIn(
  email: string,
  password: string
) {
  return supabase.auth.signInWithPassword({
    email: email.trim(),
    password,
  })
}

export async function signOut() {
  return supabase.auth.signOut()
}

export async function getSession() {
  return supabase.auth.getSession()
}

export async function getCurrentUser() {
  return supabase.auth.getUser()
}

export async function resetPassword(email: string) {
  return supabase.auth.resetPasswordForEmail(
    email.trim(),
    {
      redirectTo: window.location.origin,
    }
  )
}

export async function updatePassword(
  password: string
) {
  return supabase.auth.updateUser({
    password,
  })
}