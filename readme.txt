NEW POST
--------
In VS Code: Ctrl+Shift+P -> "Tasks: Run Task" -> "New blog post", enter the title.
This creates _posts/YYYY-MM-DD-<title>.md with front matter and opens it.

From a terminal:  .\_tools\new-post.ps1 -Title "Mein Titel"
In any .md file:  type "post" + Ctrl+Space to insert the front matter snippet.

PUBLISH
-------
Commit and push to main. GitHub Actions builds and deploys the site.

LOCAL PREVIEW (optional, needs Ruby + DevKit installed)
-------------
bundle install
bundle exec jekyll serve
(or the VS Code task "Preview site locally"), then open http://localhost:4000
