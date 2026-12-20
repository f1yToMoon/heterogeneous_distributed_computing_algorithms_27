#ifndef OPENGL_HH
#define OPENGL_HH

#include "theora.hh"

int window_width = 800, window_height = 600;
thx::screen_recorder recorder("out.ogv", window_width, window_height);

void init_opengl(float point_size) {
    glEnable(GL_MULTISAMPLE);
    glEnable(GL_POINT_SMOOTH);
    glHint(GL_POINT_SMOOTH_HINT, GL_NICEST);
    glPointSize(point_size);
    glClearColor(0.9f,0.9f,0.9f,1);
    glMatrixMode(GL_PROJECTION);
}

void on_reshape(GLint new_width, GLint new_height) {
    window_width = new_width, window_height = new_height;
    glViewport(0, 0, window_width, window_height);
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    gluOrtho2D(0, window_width, 0, window_height);
}

#endif // vim:filetype=cpp
