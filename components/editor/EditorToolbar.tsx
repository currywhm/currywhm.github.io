'use client'
import type { Editor } from '@tiptap/react'
import {
  Bold, Italic, Underline, Strikethrough, Code, Link2,
  AlignLeft, AlignCenter, AlignRight, AlignJustify,
  List, ListOrdered, Quote, Minus, Table, Image as ImageIcon,
  Highlighter, Type, Undo, Redo
} from 'lucide-react'
import { cn } from '@/lib/utils'
import toast from 'react-hot-toast'

function Btn({ active, onClick, children, title }: { active?: boolean; onClick: () => void; children: React.ReactNode; title?: string }) {
  return (
    <button
      type="button"
      title={title}
      onClick={onClick}
      className={cn(
        'p-1.5 rounded text-sm transition-colors',
        active ? 'bg-cyber-accent/20 text-cyber-accent' : 'text-cyber-muted hover:text-cyber-text hover:bg-cyber-surface'
      )}
    >
      {children}
    </button>
  )
}

function Divider() {
  return <div className="w-px h-5 bg-cyber-border mx-1" />
}

export default function EditorToolbar({ editor }: { editor: Editor | null }) {
  if (!editor) return null

  async function insertImage() {
    const input = document.createElement('input')
    input.type = 'file'
    input.accept = 'image/*'
    input.onchange = async () => {
      const file = input.files?.[0]
      if (!file) return
      const fd = new FormData()
      fd.append('file', file)
      const res = await fetch('/api/upload', { method: 'POST', body: fd })
      if (!res.ok) { toast.error('上传失败'); return }
      const { path } = await res.json()
      editor?.chain().focus().setImage({ src: path }).run()
    }
    input.click()
  }

  function setLink() {
    const url = window.prompt('输入链接URL')
    if (!url) return
    editor!.chain().focus().setLink({ href: url }).run()
  }

  return (
    <div className="flex flex-wrap items-center gap-0.5 p-2 border-b border-cyber-border bg-cyber-surface">
      <Btn onClick={() => editor.chain().focus().undo().run()} title="撤销"><Undo className="w-4 h-4" /></Btn>
      <Btn onClick={() => editor.chain().focus().redo().run()} title="重做"><Redo className="w-4 h-4" /></Btn>
      <Divider />

      <select
        className="bg-cyber-surface border border-cyber-border rounded text-xs text-cyber-muted px-1.5 py-1 focus:outline-none focus:border-cyber-accent"
        onChange={e => {
          const v = e.target.value
          if (v === 'p') editor.chain().focus().setParagraph().run()
          else editor.chain().focus().toggleHeading({ level: parseInt(v) as 1|2|3|4 }).run()
        }}
      >
        <option value="p">正文</option>
        <option value="1">标题1</option>
        <option value="2">标题2</option>
        <option value="3">标题3</option>
        <option value="4">标题4</option>
      </select>

      <select
        className="bg-cyber-surface border border-cyber-border rounded text-xs text-cyber-muted px-1.5 py-1 focus:outline-none focus:border-cyber-accent ml-1"
        onChange={e => editor.chain().focus().setFontFamily(e.target.value).run()}
      >
        <option value="Inter">Inter</option>
        <option value="JetBrains Mono">Mono</option>
        <option value="serif">Serif</option>
        <option value="sans-serif">Sans</option>
      </select>
      <Divider />

      <Btn active={editor.isActive('bold')} onClick={() => editor.chain().focus().toggleBold().run()} title="粗体"><Bold className="w-4 h-4" /></Btn>
      <Btn active={editor.isActive('italic')} onClick={() => editor.chain().focus().toggleItalic().run()} title="斜体"><Italic className="w-4 h-4" /></Btn>
      <Btn active={editor.isActive('underline')} onClick={() => editor.chain().focus().toggleUnderline().run()} title="下划线"><Underline className="w-4 h-4" /></Btn>
      <Btn active={editor.isActive('strike')} onClick={() => editor.chain().focus().toggleStrike().run()} title="删除线"><Strikethrough className="w-4 h-4" /></Btn>
      <Btn active={editor.isActive('code')} onClick={() => editor.chain().focus().toggleCode().run()} title="行内代码"><Code className="w-4 h-4" /></Btn>
      <Btn active={editor.isActive('highlight')} onClick={() => editor.chain().focus().toggleHighlight().run()} title="高亮"><Highlighter className="w-4 h-4" /></Btn>
      <Divider />

      <input type="color" title="文字颜色" className="w-6 h-6 rounded cursor-pointer bg-transparent border-0" onChange={e => editor.chain().focus().setColor(e.target.value).run()} />
      <Divider />

      <Btn active={editor.isActive({ textAlign: 'left' })} onClick={() => editor.chain().focus().setTextAlign('left').run()} title="左对齐"><AlignLeft className="w-4 h-4" /></Btn>
      <Btn active={editor.isActive({ textAlign: 'center' })} onClick={() => editor.chain().focus().setTextAlign('center').run()} title="居中"><AlignCenter className="w-4 h-4" /></Btn>
      <Btn active={editor.isActive({ textAlign: 'right' })} onClick={() => editor.chain().focus().setTextAlign('right').run()} title="右对齐"><AlignRight className="w-4 h-4" /></Btn>
      <Btn active={editor.isActive({ textAlign: 'justify' })} onClick={() => editor.chain().focus().setTextAlign('justify').run()} title="两端对齐"><AlignJustify className="w-4 h-4" /></Btn>
      <Divider />

      <Btn active={editor.isActive('bulletList')} onClick={() => editor.chain().focus().toggleBulletList().run()} title="无序列表"><List className="w-4 h-4" /></Btn>
      <Btn active={editor.isActive('orderedList')} onClick={() => editor.chain().focus().toggleOrderedList().run()} title="有序列表"><ListOrdered className="w-4 h-4" /></Btn>
      <Btn active={editor.isActive('blockquote')} onClick={() => editor.chain().focus().toggleBlockquote().run()} title="引用"><Quote className="w-4 h-4" /></Btn>
      <Btn active={editor.isActive('codeBlock')} onClick={() => editor.chain().focus().toggleCodeBlock().run()} title="代码块"><Type className="w-4 h-4" /></Btn>
      <Btn onClick={() => editor.chain().focus().setHorizontalRule().run()} title="分割线"><Minus className="w-4 h-4" /></Btn>
      <Divider />

      <Btn onClick={() => editor.chain().focus().insertTable({ rows: 3, cols: 3, withHeaderRow: true }).run()} title="插入表格"><Table className="w-4 h-4" /></Btn>
      <Btn onClick={insertImage} title="插入图片"><ImageIcon className="w-4 h-4" /></Btn>
      <Btn active={editor.isActive('link')} onClick={setLink} title="插入链接"><Link2 className="w-4 h-4" /></Btn>
    </div>
  )
}
